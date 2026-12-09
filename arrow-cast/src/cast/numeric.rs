// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Cast support for numeric and boolean arrays.

use crate::cast::*;

/// Convert Array into a PrimitiveArray of type, and apply numeric cast
pub(crate) fn cast_numeric_arrays<FROM, TO>(
    from: &dyn Array,
    cast_options: &CastContext,
) -> Result<ArrayRef, ArrowError>
where
    FROM: ArrowPrimitiveType,
    TO: ArrowPrimitiveType,
    FROM::Native: NumCast + NumericNative + AsPrimitive<TO::Native>,
    TO::Native: NumCast + NumericNative,
{
    let from = from.as_primitive::<FROM>();
    if let Some(conversion) = &cast_options.conversion {
        return conversion_numeric_cast::<FROM, TO>(from, conversion);
    }
    let array: PrimitiveArray<TO> = if const {
        is_infallible_numeric_cast(
            <FROM::Native as NumericNative>::KIND,
            <TO::Native as NumericNative>::KIND,
        )
    } {
        // This cast cannot fail, so the fastest kernel, `unary`, can be used.
        from.unary(|v| num_cast(v).expect("numeric cast is infallible"))
    } else if cast_options.safe {
        // If the value can't be cast to the `TO::Native`, return null
        from.unary_opt(num_cast)
    } else {
        // If the value can't be cast to the `TO::Native`, return error
        from.try_unary(|v| {
            num_cast(v).ok_or_else(|| {
                ArrowError::CastError(format!("Can't cast value {v:?} to type {}", TO::DATA_TYPE))
            })
        })?
    };
    Ok(Arc::new(array))
}

/// Cast `from` to `R` as the Arrow C++ numeric cast kernels do under
/// `conversion`: values convert as C++ `static_cast` converts them (half
/// floats through `f32`), and unless permitted, a valid integer that does
/// not fit an integer target, a float that does not convert to an integer
/// exactly, or an integer beyond the exactly representable range of a float
/// target is refused. A null slot's value is never checked.
///
/// A float outside the range of an integer target converts saturating, where
/// C++ `static_cast` is undefined.
fn conversion_numeric_cast<T, R>(
    from: &PrimitiveArray<T>,
    conversion: &ConversionOptions,
) -> Result<ArrayRef, ArrowError>
where
    T: ArrowPrimitiveType,
    R: ArrowPrimitiveType,
    T::Native: NumCast + AsPrimitive<R::Native>,
    R::Native: NumCast,
{
    type Check<T, R> = Option<Box<dyn Fn(T, R) -> Result<(), ArrowError>>>;
    let check: Check<T::Native, R::Native> =
        match (T::DATA_TYPE.is_integer(), R::DATA_TYPE.is_integer()) {
            (true, true) if !conversion.allow_int_overflow => {
                Some(Box::new(|value: T::Native, _| {
                    match num_cast::<T::Native, R::Native>(value) {
                        Some(_) => Ok(()),
                        None => Err(ArrowError::CastError(format!(
                            "Integer value {value:?} not in range: {} to {}",
                            integer_bound::<R>(false),
                            integer_bound::<R>(true),
                        ))),
                    }
                }))
            }
            (false, true) if !conversion.allow_float_truncate => {
                // `as_` saturates, and the saturated maximum of a 64 bit
                // integer can round back to the out of range float, so the
                // range is checked before the value.
                Some(Box::new(|value: T::Native, out: R::Native| {
                    if num_cast::<T::Native, R::Native>(value).is_some()
                        && value.to_f64() == out.to_f64()
                    {
                        Ok(())
                    } else {
                        Err(ArrowError::CastError(format!(
                            "Float value {value:?} was truncated converting to {}",
                            R::DATA_TYPE
                        )))
                    }
                }))
            }
            (true, false) if !conversion.allow_float_truncate => {
                integer_to_float_bound(&T::DATA_TYPE, &R::DATA_TYPE).map(|limit| {
                    let lower = if T::DATA_TYPE.is_signed_integer() {
                        -limit
                    } else {
                        0
                    };
                    Box::new(move |value: T::Native, _| {
                        let value = value.to_i128().expect("an integer widens to i128");
                        if (lower..=limit).contains(&value) {
                            Ok(())
                        } else {
                            Err(ArrowError::CastError(format!(
                                "Integer value {value} not in range: {lower} to {limit}"
                            )))
                        }
                    })
                        as Box<dyn Fn(T::Native, R::Native) -> Result<(), ArrowError>>
                })
            }
            _ => None,
        };
    let Some(check) = check else {
        return Ok(Arc::new(from.unary::<_, R>(|value| value.as_())));
    };
    Ok(Arc::new(from.try_unary::<_, R, _>(|value| {
        let out = value.as_();
        check(value, out).map(|()| out)
    })?))
}

/// The bound `limit` of Arrow C++ `CheckForIntegerToFloatingTruncation`: a
/// cast of integer type `from` to float type `to` is exact for values in
/// `-limit..=limit`, or `None` when every value of `from` is exact.
fn integer_to_float_bound(from: &DataType, to: &DataType) -> Option<i128> {
    use DataType::*;
    match (from, to) {
        (Int8 | Int16 | UInt8 | UInt16, _) | (Int32 | UInt32, Float64) => None,
        (Int32 | UInt32, _) | (Int64 | UInt64, Float32) => Some(1 << 24),
        _ => Some(1 << 53),
    }
}

/// The smallest or largest value of integer type `R`.
fn integer_bound<R: ArrowPrimitiveType>(max: bool) -> i128 {
    use DataType::*;
    match (R::DATA_TYPE, max) {
        (Int8, false) => i8::MIN.into(),
        (Int8, true) => i8::MAX.into(),
        (Int16, false) => i16::MIN.into(),
        (Int16, true) => i16::MAX.into(),
        (Int32, false) => i32::MIN.into(),
        (Int32, true) => i32::MAX.into(),
        (Int64, false) => i64::MIN.into(),
        (Int64, true) => i64::MAX.into(),
        (UInt8, true) => u8::MAX.into(),
        (UInt16, true) => u16::MAX.into(),
        (UInt32, true) => u32::MAX.into(),
        (UInt64, true) => u64::MAX.into(),
        _ => 0,
    }
}

/// Properties of a numeric native type that decide whether [`num_cast`] to
/// another numeric type can fail.
#[derive(Clone, Copy)]
pub(crate) struct NumericKind {
    float: bool,
    signed: bool,
    bits: u32,
}

/// A native type with a [`NumericKind`].
pub(crate) trait NumericNative {
    const KIND: NumericKind;
}

macro_rules! numeric_native {
    ($($t:ty => $float:literal, $signed:literal;)*) => {$(
        impl NumericNative for $t {
            const KIND: NumericKind = NumericKind {
                float: $float,
                signed: $signed,
                bits: 8 * std::mem::size_of::<$t>() as u32,
            };
        }
    )*};
}

numeric_native! {
    u8 => false, false;
    u16 => false, false;
    u32 => false, false;
    u64 => false, false;
    i8 => false, true;
    i16 => false, true;
    i32 => false, true;
    i64 => false, true;
    half::f16 => true, true;
    f32 => true, true;
    f64 => true, true;
}

/// Returns true if [`num_cast`] succeeds for every value of `from` when casting
/// to `to`: every cast to a float, and integer casts whose target holds every
/// source value.
///
/// This must hold for every bit pattern of the source type, not only for the
/// valid values of a particular array, because [`PrimitiveArray::unary`] applies
/// the conversion to null slots as well, and their contents are arbitrary.
pub(crate) const fn is_infallible_numeric_cast(from: NumericKind, to: NumericKind) -> bool {
    if to.float {
        true
    } else if from.float {
        false
    } else if from.signed == to.signed {
        to.bits >= from.bits
    } else {
        // Only an unsigned source fits a strictly wider signed target.
        !from.signed && to.bits > from.bits
    }
}

/// Natural cast between numeric types
/// Return None if the input `value` can't be casted to type `O`.
#[inline]
pub fn num_cast<I, O>(value: I) -> Option<O>
where
    I: NumCast,
    O: NumCast,
{
    num_traits::cast::cast::<I, O>(value)
}

/// Cast numeric types to Boolean
///
/// Any zero value returns `false` while non-zero returns `true`
pub(crate) fn cast_numeric_to_bool<FROM>(from: &dyn Array) -> Result<ArrayRef, ArrowError>
where
    FROM: ArrowPrimitiveType,
{
    Ok(Arc::new(BooleanArray::from_unary(
        from.as_primitive::<FROM>(),
        cast_num_to_bool,
    )))
}

/// Cast numeric types to boolean
#[inline]
pub fn cast_num_to_bool<I>(value: I) -> bool
where
    I: Default + PartialEq,
{
    value != I::default()
}

/// Cast Boolean types to numeric
///
/// `false` returns 0 while `true` returns 1
pub(crate) fn cast_bool_to_numeric<TO>(
    from: &dyn Array,
    cast_options: &CastOptions,
) -> Result<ArrayRef, ArrowError>
where
    TO: ArrowPrimitiveType,
{
    Ok(Arc::new(bool_to_numeric_cast::<TO>(
        from.as_any().downcast_ref::<BooleanArray>().unwrap(),
        cast_options,
    )))
}

fn bool_to_numeric_cast<T>(from: &BooleanArray, _cast_options: &CastOptions) -> PrimitiveArray<T>
where
    T: ArrowPrimitiveType,
{
    let to_numeric = |bits: u64, i: usize| {
        if bits & (1 << i) != 0 {
            T::Native::ONE
        } else {
            T::Native::ZERO
        }
    };
    // Unpack a 64-bit word at a time: the fixed-size inner loop helps the
    // compiler vectorize the conversion.
    let chunks = from.values().bit_chunks();
    let mut values = Vec::with_capacity(from.len());
    for bits in &chunks {
        values.extend((0..64).map(|i| to_numeric(bits, i)));
    }
    let bits = chunks.remainder_bits();
    values.extend((0..chunks.remainder_len()).map(|i| to_numeric(bits, i)));
    PrimitiveArray::new(values.into(), from.nulls().cloned())
}

/// Cast single bool value to numeric value.
#[inline]
pub fn single_bool_to_numeric<O>(value: bool) -> Option<O>
where
    O: num_traits::NumCast + Default,
{
    if value {
        // a workaround to cast a primitive to type O, infallible
        num_traits::cast::cast(1)
    } else {
        Some(O::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::types::*;
    use half::f16;

    /// Checks the fast-path classification against `num_cast` for every pair of
    /// numeric types. `num_cast` fails only on values outside the target's range,
    /// so each type's extremes decide, plus NaN for floats.
    #[test]
    fn test_is_infallible_numeric_cast() {
        macro_rules! check {
            ($from:ty => $values:expr, [$($to:ty),*]) => {$(
                let infallible = is_infallible_numeric_cast(
                    <<$from as ArrowPrimitiveType>::Native as NumericNative>::KIND,
                    <<$to as ArrowPrimitiveType>::Native as NumericNative>::KIND,
                );
                let succeeds = $values
                    .iter()
                    .all(|&v| num_cast::<_, <$to as ArrowPrimitiveType>::Native>(v).is_some());
                assert_eq!(
                    infallible,
                    succeeds,
                    "{} to {}",
                    <$from as ArrowPrimitiveType>::DATA_TYPE,
                    <$to as ArrowPrimitiveType>::DATA_TYPE
                );
            )*};
        }
        macro_rules! check_all {
            ($($from:ty => $values:expr),* $(,)?) => {$(
                check!($from => $values, [
                    UInt8Type, UInt16Type, UInt32Type, UInt64Type, Int8Type, Int16Type,
                    Int32Type, Int64Type, Float16Type, Float32Type, Float64Type
                ]);
            )*};
        }
        check_all! {
            UInt8Type => [u8::MIN, u8::MAX],
            UInt16Type => [u16::MIN, u16::MAX],
            UInt32Type => [u32::MIN, u32::MAX],
            UInt64Type => [u64::MIN, u64::MAX],
            Int8Type => [i8::MIN, i8::MAX],
            Int16Type => [i16::MIN, i16::MAX],
            Int32Type => [i32::MIN, i32::MAX],
            Int64Type => [i64::MIN, i64::MAX],
            Float16Type => [f16::MIN, f16::MAX, f16::NAN],
            Float32Type => [f32::MIN, f32::MAX, f32::NAN],
            Float64Type => [f64::MIN, f64::MAX, f64::NAN],
        }
    }
}
