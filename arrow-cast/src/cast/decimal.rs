// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::cast::*;
use crate::parse::{DecimalParseError, parse_decimal_checked};

/// A utility trait that provides checked conversions between
/// decimal types inspired by [`NumCast`]
pub trait DecimalCast: Sized {
    /// Convert the decimal to an i32
    fn to_i32(self) -> Option<i32>;

    /// Convert the decimal to an i64
    fn to_i64(self) -> Option<i64>;

    /// Convert the decimal to an i128
    fn to_i128(self) -> Option<i128>;

    /// Convert the decimal to an i256
    fn to_i256(self) -> Option<i256>;

    /// Convert a decimal from a decimal
    fn from_decimal<T: DecimalCast>(n: T) -> Option<Self>;

    /// Convert a decimal from a f64
    fn from_f64(n: f64) -> Option<Self>;
}

impl DecimalCast for i32 {
    fn to_i32(self) -> Option<i32> {
        Some(self)
    }

    fn to_i64(self) -> Option<i64> {
        Some(self as i64)
    }

    fn to_i128(self) -> Option<i128> {
        Some(self as i128)
    }

    fn to_i256(self) -> Option<i256> {
        Some(i256::from_i128(self as i128))
    }

    fn from_decimal<T: DecimalCast>(n: T) -> Option<Self> {
        n.to_i32()
    }

    fn from_f64(n: f64) -> Option<Self> {
        n.to_i32()
    }
}

impl DecimalCast for i64 {
    fn to_i32(self) -> Option<i32> {
        i32::try_from(self).ok()
    }

    fn to_i64(self) -> Option<i64> {
        Some(self)
    }

    fn to_i128(self) -> Option<i128> {
        Some(self as i128)
    }

    fn to_i256(self) -> Option<i256> {
        Some(i256::from_i128(self as i128))
    }

    fn from_decimal<T: DecimalCast>(n: T) -> Option<Self> {
        n.to_i64()
    }

    fn from_f64(n: f64) -> Option<Self> {
        // Call implementation explicitly otherwise this resolves to `to_i64`
        // in arrow-buffer that behaves differently.
        num_traits::ToPrimitive::to_i64(&n)
    }
}

impl DecimalCast for i128 {
    fn to_i32(self) -> Option<i32> {
        i32::try_from(self).ok()
    }

    fn to_i64(self) -> Option<i64> {
        i64::try_from(self).ok()
    }

    fn to_i128(self) -> Option<i128> {
        Some(self)
    }

    fn to_i256(self) -> Option<i256> {
        Some(i256::from_i128(self))
    }

    fn from_decimal<T: DecimalCast>(n: T) -> Option<Self> {
        n.to_i128()
    }

    fn from_f64(n: f64) -> Option<Self> {
        n.to_i128()
    }
}

impl DecimalCast for i256 {
    fn to_i32(self) -> Option<i32> {
        self.to_i128().map(|x| i32::try_from(x).ok())?
    }

    fn to_i64(self) -> Option<i64> {
        self.to_i128().map(|x| i64::try_from(x).ok())?
    }

    fn to_i128(self) -> Option<i128> {
        self.to_i128()
    }

    fn to_i256(self) -> Option<i256> {
        Some(self)
    }

    fn from_decimal<T: DecimalCast>(n: T) -> Option<Self> {
        n.to_i256()
    }

    fn from_f64(n: f64) -> Option<Self> {
        i256::from_f64(n)
    }
}

/// Construct closures to upscale decimals from `(input_precision, input_scale)` to
/// `(output_precision, output_scale)`.
///
/// Returns `(f_fallible, f_infallible)` where:
/// * `f_fallible` yields `None` when the requested cast would overflow
/// * `f_infallible` is present only when every input is guaranteed to succeed; otherwise it is `None`
///   and callers must fall back to `f_fallible`
///
/// Returns `None` if the required scale increase `delta_scale = output_scale - input_scale`
/// exceeds the supported precomputed precision table `O::MAX_FOR_EACH_PRECISION`.
/// In that case, the caller should treat this as an overflow for the output scale
/// and handle it accordingly (e.g., return a cast error).
#[expect(clippy::type_complexity)]
fn make_upscaler<I: DecimalType, O: DecimalType>(
    input_precision: u8,
    input_scale: i8,
    output_precision: u8,
    output_scale: i8,
) -> Option<(
    impl Fn(I::Native) -> Option<O::Native>,
    Option<impl Fn(I::Native) -> O::Native>,
)>
where
    I::Native: DecimalCast + ArrowNativeTypeOp,
    O::Native: DecimalCast + ArrowNativeTypeOp,
{
    let delta_scale = output_scale as i16 - input_scale as i16;

    // O::MAX_FOR_EACH_PRECISION[k] stores 10^k - 1 (e.g., 9, 99, 999, ...).
    // Adding 1 yields exactly 10^k without computing a power at runtime.
    // Using the precomputed table avoids pow(10, k) and its checked/overflow
    // handling, which is faster and simpler for scaling by 10^delta_scale.
    let max = O::MAX_FOR_EACH_PRECISION.get(delta_scale as usize)?;
    let mul = max.add_wrapping(O::Native::ONE);
    let f_fallible = move |x| O::Native::from_decimal(x)?.mul_checked(mul).ok();

    // if the gain in precision (digits) is greater than the multiplication due to scaling
    // every number will fit into the output type
    // Example: If we are starting with any number of precision 5 [xxxxx],
    // then an increase of scale by 3 will have the following effect on the representation:
    // [xxxxx] -> [xxxxx000], so for the cast to be infallible, the output type
    // needs to provide at least 8 digits precision
    let is_infallible_cast = (input_precision as i16) + delta_scale <= (output_precision as i16);
    let f_infallible = is_infallible_cast
        .then_some(move |x| O::Native::from_decimal(x).unwrap().mul_wrapping(mul));
    Some((f_fallible, f_infallible))
}

/// Construct closures to downscale decimals from `(input_precision, input_scale)` to
/// `(output_precision, output_scale)`.
///
/// Returns `(f_fallible, f_infallible)` where:
/// * `f_fallible` yields `None` when the requested cast would overflow
/// * `f_infallible` is present only when every input is guaranteed to succeed; otherwise it is `None`
///   and callers must fall back to `f_fallible`
///
/// Returns `None` if the required scale reduction `delta_scale = input_scale - output_scale`
/// exceeds the supported precomputed precision table `I::MAX_FOR_EACH_PRECISION`.
/// In this scenario, any value would round to zero (e.g., dividing by 10^k where k exceeds the
/// available precision). Callers should therefore produce zero values (preserving nulls) rather
/// than returning an error.
#[expect(clippy::type_complexity)]
fn make_downscaler<I: DecimalType, O: DecimalType>(
    input_precision: u8,
    input_scale: i8,
    output_precision: u8,
    output_scale: i8,
) -> Option<(
    impl Fn(I::Native) -> Option<O::Native>,
    Option<impl Fn(I::Native) -> O::Native>,
)>
where
    I::Native: DecimalCast + ArrowNativeTypeOp,
    O::Native: DecimalCast + ArrowNativeTypeOp,
{
    let delta_scale = input_scale as i16 - output_scale as i16;

    // delta_scale is guaranteed to be > 0, but may also be larger than I::MAX_PRECISION. If so, the
    // scale change divides out more digits than the input has precision and the result of the cast
    // is always zero. For example, if we try to apply delta_scale=10 a decimal32 value, the largest
    // possible result is 999999999/10000000000 = 0.0999999999, which rounds to zero. Smaller values
    // (e.g. 1/10000000000) or larger delta_scale (e.g. 999999999/10000000000000) produce even
    // smaller results, which also round to zero. In that case, just return an array of zeros.
    let max = I::MAX_FOR_EACH_PRECISION.get(delta_scale as usize)?;

    let div = max.add_wrapping(I::Native::ONE);
    let half = div.div_wrapping(I::Native::ONE.add_wrapping(I::Native::ONE));
    let half_neg = half.neg_wrapping();

    let f_fallible = move |x: I::Native| {
        // div is >= 10 and so this cannot overflow
        let (d, r) = x.div_rem_wrapping(div);

        // Round result
        let adjusted = match x >= I::Native::ZERO {
            true if r >= half => d.add_wrapping(I::Native::ONE),
            false if r <= half_neg => d.sub_wrapping(I::Native::ONE),
            _ => d,
        };
        O::Native::from_decimal(adjusted)
    };

    // if the reduction of the input number through scaling (dividing) is greater
    // than a possible precision loss (plus potential increase via rounding)
    // every input number will fit into the output type
    // Example: If we are starting with any number of precision 5 [xxxxx],
    // then and decrease the scale by 3 will have the following effect on the representation:
    // [xxxxx] -> [xx] (+ 1 possibly, due to rounding).
    // The rounding may add a digit, so the cast to be infallible,
    // the output type needs to have at least 3 digits of precision.
    // e.g. Decimal(5, 3) 99.999 to Decimal(3, 0) will result in 100:
    // [99999] -> [99] + 1 = [100], a cast to Decimal(2, 0) would not be possible
    let is_infallible_cast = (input_precision as i16) - delta_scale < (output_precision as i16);
    let f_infallible = is_infallible_cast.then_some(move |x| f_fallible(x).unwrap());
    Some((f_fallible, f_infallible))
}

/// Apply the rescaler function to the value.
/// If the rescaler is infallible, use the infallible function.
/// Otherwise, use the fallible function and validate the precision.
fn apply_rescaler<I: DecimalType, O: DecimalType>(
    value: I::Native,
    output_precision: u8,
    f: impl Fn(I::Native) -> Option<O::Native>,
    f_infallible: Option<impl Fn(I::Native) -> O::Native>,
) -> Option<O::Native>
where
    I::Native: DecimalCast,
    O::Native: DecimalCast,
{
    if let Some(f_infallible) = f_infallible {
        Some(f_infallible(value))
    } else {
        f(value).filter(|v| O::is_valid_decimal_precision(*v, output_precision))
    }
}

/// Rescales a decimal value from `(input_precision, input_scale)` to
/// `(output_precision, output_scale)` and returns the converted number when it fits
/// within the output precision.
///
/// The function first validates that the requested precision and scale are supported for
/// both the source and destination decimal types. It then either upscales (multiplying
/// by an appropriate power of ten) or downscales (dividing with rounding) the input value.
/// When the scaling factor exceeds the precision table of the destination type, the value
/// is treated as an overflow for upscaling, or rounded to zero for downscaling (as any
/// possible result would be zero at the requested scale).
///
/// This mirrors the column-oriented helpers of decimal casting but operates on a single value
/// (row-level) instead of an entire array.
///
/// Returns `None` if the value cannot be represented with the requested precision.
pub fn rescale_decimal<I: DecimalType, O: DecimalType>(
    value: I::Native,
    input_precision: u8,
    input_scale: i8,
    output_precision: u8,
    output_scale: i8,
) -> Option<O::Native>
where
    I::Native: DecimalCast + ArrowNativeTypeOp,
    O::Native: DecimalCast + ArrowNativeTypeOp,
{
    validate_decimal_precision_and_scale::<I>(input_precision, input_scale).ok()?;
    validate_decimal_precision_and_scale::<O>(output_precision, output_scale).ok()?;

    if input_scale <= output_scale {
        let (f, f_infallible) =
            make_upscaler::<I, O>(input_precision, input_scale, output_precision, output_scale)?;
        apply_rescaler::<I, O>(value, output_precision, f, f_infallible)
    } else {
        let Some((f, f_infallible)) =
            make_downscaler::<I, O>(input_precision, input_scale, output_precision, output_scale)
        else {
            // Scale reduction exceeds supported precision; result mathematically rounds to zero
            return Some(O::Native::ZERO);
        };
        apply_rescaler::<I, O>(value, output_precision, f, f_infallible)
    }
}

fn cast_decimal_to_decimal_error<I, O>(
    output_precision: u8,
    output_scale: i8,
) -> impl Fn(<I as ArrowPrimitiveType>::Native) -> ArrowError
where
    I: DecimalType,
    O: DecimalType,
    I::Native: DecimalCast + ArrowNativeTypeOp,
    O::Native: DecimalCast + ArrowNativeTypeOp,
{
    move |x: I::Native| {
        ArrowError::CastError(format!(
            "Cannot cast to {}({}, {}). Overflowing on {:?}",
            O::PREFIX,
            output_precision,
            output_scale,
            x
        ))
    }
}

fn apply_decimal_cast<I: DecimalType, O: DecimalType>(
    array: &PrimitiveArray<I>,
    output_precision: u8,
    output_scale: i8,
    f_fallible: impl Fn(I::Native) -> Option<O::Native>,
    f_infallible: Option<impl Fn(I::Native) -> O::Native>,
    cast_options: &CastOptions,
) -> Result<PrimitiveArray<O>, ArrowError>
where
    I::Native: DecimalCast + ArrowNativeTypeOp,
    O::Native: DecimalCast + ArrowNativeTypeOp,
{
    let array = if let Some(f_infallible) = f_infallible {
        array.unary(f_infallible)
    } else if cast_options.safe {
        array.unary_opt(|x| {
            f_fallible(x).filter(|v| O::is_valid_decimal_precision(*v, output_precision))
        })
    } else {
        let error = cast_decimal_to_decimal_error::<I, O>(output_precision, output_scale);
        array.try_unary(|x| {
            let v = f_fallible(x).ok_or_else(|| error(x))?;
            O::validate_decimal_precision(v, output_precision, output_scale).map(|()| v)
        })?
    };
    Ok(array)
}

fn convert_to_smaller_scale_decimal<I, O>(
    array: &PrimitiveArray<I>,
    input_precision: u8,
    input_scale: i8,
    output_precision: u8,
    output_scale: i8,
    cast_options: &CastOptions,
) -> Result<PrimitiveArray<O>, ArrowError>
where
    I: DecimalType,
    O: DecimalType,
    I::Native: DecimalCast + ArrowNativeTypeOp,
    O::Native: DecimalCast + ArrowNativeTypeOp,
{
    if let Some((f_fallible, f_infallible)) =
        make_downscaler::<I, O>(input_precision, input_scale, output_precision, output_scale)
    {
        apply_decimal_cast(
            array,
            output_precision,
            output_scale,
            f_fallible,
            f_infallible,
            cast_options,
        )
    } else {
        // Scale reduction exceeds supported precision; result mathematically rounds to zero
        let zeros = vec![O::Native::ZERO; array.len()];
        Ok(PrimitiveArray::new(zeros.into(), array.nulls().cloned()))
    }
}

fn convert_to_bigger_or_equal_scale_decimal<I, O>(
    array: &PrimitiveArray<I>,
    input_precision: u8,
    input_scale: i8,
    output_precision: u8,
    output_scale: i8,
    cast_options: &CastOptions,
) -> Result<PrimitiveArray<O>, ArrowError>
where
    I: DecimalType,
    O: DecimalType,
    I::Native: DecimalCast + ArrowNativeTypeOp,
    O::Native: DecimalCast + ArrowNativeTypeOp,
{
    if let Some((f, f_infallible)) =
        make_upscaler::<I, O>(input_precision, input_scale, output_precision, output_scale)
    {
        apply_decimal_cast(
            array,
            output_precision,
            output_scale,
            f,
            f_infallible,
            cast_options,
        )
    } else {
        // Scale increase exceeds supported precision; return overflow error
        Err(ArrowError::CastError(format!(
            "Cannot cast to {}({}, {}). Value overflows for output scale",
            O::PREFIX,
            output_precision,
            output_scale
        )))
    }
}

// Only support one type of decimal cast operations
pub(crate) fn cast_decimal_to_decimal_same_type<T>(
    array: &PrimitiveArray<T>,
    input_precision: u8,
    input_scale: i8,
    output_precision: u8,
    output_scale: i8,
    cast_options: &CastOptions,
) -> Result<ArrayRef, ArrowError>
where
    T: DecimalType,
    T::Native: DecimalCast + ArrowNativeTypeOp,
{
    let array: PrimitiveArray<T> =
        if input_scale == output_scale && input_precision <= output_precision {
            array.clone()
        } else if input_scale <= output_scale {
            convert_to_bigger_or_equal_scale_decimal::<T, T>(
                array,
                input_precision,
                input_scale,
                output_precision,
                output_scale,
                cast_options,
            )?
        } else {
            // input_scale > output_scale
            convert_to_smaller_scale_decimal::<T, T>(
                array,
                input_precision,
                input_scale,
                output_precision,
                output_scale,
                cast_options,
            )?
        };

    Ok(Arc::new(array.with_precision_and_scale(
        output_precision,
        output_scale,
    )?))
}

// Support two different types of decimal cast operations
pub(crate) fn cast_decimal_to_decimal<I, O>(
    array: &PrimitiveArray<I>,
    input_precision: u8,
    input_scale: i8,
    output_precision: u8,
    output_scale: i8,
    cast_options: &CastOptions,
) -> Result<ArrayRef, ArrowError>
where
    I: DecimalType,
    O: DecimalType,
    I::Native: DecimalCast + ArrowNativeTypeOp,
    O::Native: DecimalCast + ArrowNativeTypeOp,
{
    let array: PrimitiveArray<O> = if input_scale > output_scale {
        convert_to_smaller_scale_decimal::<I, O>(
            array,
            input_precision,
            input_scale,
            output_precision,
            output_scale,
            cast_options,
        )?
    } else {
        convert_to_bigger_or_equal_scale_decimal::<I, O>(
            array,
            input_precision,
            input_scale,
            output_precision,
            output_scale,
            cast_options,
        )?
    };

    Ok(Arc::new(array.with_precision_and_scale(
        output_precision,
        output_scale,
    )?))
}

/// Parses the given string as a decimal with the given scale, returning the
/// unscaled representation in the decimal type's native integer (e.g. `i32`
/// for `Decimal32Type`, `i256` for `Decimal256Type`).
///
/// Returns an error if the input is not a valid decimal string, or if the
/// scaled and rounded value does not fit the maximum precision of the decimal
/// type. The caller is responsible for validating the result against any
/// smaller target precision.
#[deprecated(
    since = "60.0.0",
    note = "Use `arrow_cast::parse::parse_decimal` instead"
)]
pub fn parse_string_to_decimal_native<T: DecimalType>(
    value_str: &str,
    scale: usize,
) -> Result<T::Native, ArrowError> {
    let overflow = || {
        ArrowError::InvalidArgumentError(format!(
            "Cannot convert {value_str} to {}: Overflow",
            T::PREFIX
        ))
    };
    let scale = i8::try_from(scale).map_err(|_| overflow())?;
    parse_decimal_checked::<T>(value_str, T::MAX_PRECISION, scale).map_err(|e| match e {
        DecimalParseError::InvalidFormat => {
            ArrowError::InvalidArgumentError(format!("Invalid decimal format: {value_str:?}"))
        }
        DecimalParseError::Overflow => overflow(),
    })
}

pub(crate) fn generic_string_to_decimal_cast<'a, T, S>(
    from: &'a S,
    precision: u8,
    scale: i8,
    cast_options: &CastOptions,
) -> Result<PrimitiveArray<T>, ArrowError>
where
    T: DecimalType,
    &'a S: StringArrayType<'a>,
{
    if cast_options.safe {
        let iter = from
            .iter()
            .map(|v| parse_decimal_checked::<T>(v?, precision, scale).ok());
        // Benefit:
        //     15-19% faster than appending to a PrimitiveBuilder (measured
        //     with the cast_kernels string-to-decimal benchmarks)
        // Soundness:
        //     The iterator is trustedLen because it comes from a `StringArray`.
        Ok(unsafe {
            PrimitiveArray::<T>::from_trusted_len_iter(iter)
                .with_precision_and_scale(precision, scale)?
        })
    } else {
        let mut builder = PrimitiveBuilder::<T>::with_capacity(from.len());
        for v in from.iter() {
            match v {
                Some(v) => {
                    let v = parse_decimal_checked::<T>(v, precision, scale).map_err(|e| {
                        let reason = match e {
                            DecimalParseError::InvalidFormat => "invalid decimal format",
                            DecimalParseError::Overflow => "value does not fit",
                        };
                        ArrowError::CastError(format!(
                            "Cannot cast string '{v}' to value of {}({precision}, {scale}) type: {reason}",
                            T::PREFIX,
                        ))
                    })?;
                    builder.append_value(v);
                }
                None => builder.append_null(),
            }
        }
        builder.finish().with_precision_and_scale(precision, scale)
    }
}

pub(crate) fn string_to_decimal_cast<T: DecimalType, Offset: OffsetSizeTrait>(
    from: &GenericStringArray<Offset>,
    precision: u8,
    scale: i8,
    cast_options: &CastOptions,
) -> Result<PrimitiveArray<T>, ArrowError> {
    generic_string_to_decimal_cast::<T, GenericStringArray<Offset>>(
        from,
        precision,
        scale,
        cast_options,
    )
}

pub(crate) fn string_view_to_decimal_cast<T: DecimalType>(
    from: &StringViewArray,
    precision: u8,
    scale: i8,
    cast_options: &CastOptions,
) -> Result<PrimitiveArray<T>, ArrowError> {
    generic_string_to_decimal_cast::<T, StringViewArray>(from, precision, scale, cast_options)
}

/// Cast Utf8 to decimal
pub(crate) fn cast_string_to_decimal<T: DecimalType, Offset: OffsetSizeTrait>(
    from: &dyn Array,
    precision: u8,
    scale: i8,
    cast_options: &CastOptions,
) -> Result<ArrayRef, ArrowError> {
    validate_decimal_precision_and_scale::<T>(precision, scale)?;

    let result = match from.data_type() {
        DataType::Utf8View => string_view_to_decimal_cast::<T>(
            from.as_any().downcast_ref::<StringViewArray>().unwrap(),
            precision,
            scale,
            cast_options,
        )?,
        DataType::Utf8 | DataType::LargeUtf8 => string_to_decimal_cast::<T, Offset>(
            from.as_any()
                .downcast_ref::<GenericStringArray<Offset>>()
                .unwrap(),
            precision,
            scale,
            cast_options,
        )?,
        _ => unreachable!(
            "cast_to_decimal only calls cast_string_to_decimal for Utf8, LargeUtf8, or Utf8View"
        ),
    };

    Ok(Arc::new(result))
}

pub(crate) fn cast_floating_point_to_decimal<T: ArrowPrimitiveType, D>(
    array: &PrimitiveArray<T>,
    precision: u8,
    scale: i8,
    cast_options: &CastOptions,
) -> Result<ArrayRef, ArrowError>
where
    <T as ArrowPrimitiveType>::Native: AsPrimitive<f64>,
    D: DecimalType + ArrowPrimitiveType,
    <D as ArrowPrimitiveType>::Native: DecimalCast,
{
    validate_decimal_precision_and_scale::<D>(precision, scale)?;
    let mul = 10_f64.powi(scale as i32);

    if cast_options.safe {
        array
            .unary_opt::<_, D>(|v| float_to_decimal_checked::<D>(v.as_(), mul, precision).ok())
            .with_precision_and_scale(precision, scale)
            .map(|a| Arc::new(a) as ArrayRef)
    } else {
        array
            .try_unary::<_, D, _>(|v| {
                float_to_decimal_checked::<D>(v.as_(), mul, precision)
                    .map_err(|e| e.into_arrow_error(v, precision, scale))
            })?
            .with_precision_and_scale(precision, scale)
            .map(|a| Arc::new(a) as ArrayRef)
    }
}

/// Converts a floating point value to the unscaled integer representation of a decimal.
///
/// Scales the input by `10^scale` and rounds half away from zero. Returns an error
/// if the precision or scale is invalid, or the result does not fit the native
/// type or the requested precision. Non-finite inputs are rejected.
/// Use [`float_to_decimal_opt`] when the reason for failure is not needed.
///
/// ```
/// use arrow_array::types::Decimal32Type;
/// use arrow_cast::cast::float_to_decimal;
///
/// assert_eq!(float_to_decimal::<Decimal32Type>(12.345, 5, 2).unwrap(), 1235);
/// assert!(float_to_decimal::<Decimal32Type>(12345.678, 5, 2).is_err());
/// ```
#[inline]
pub fn float_to_decimal<D>(input: f64, precision: u8, scale: i8) -> Result<D::Native, ArrowError>
where
    D: DecimalType,
    D::Native: DecimalCast,
{
    validate_decimal_precision_and_scale::<D>(precision, scale)?;
    float_to_decimal_checked::<D>(input, 10_f64.powi(scale as i32), precision)
        .map_err(|e| e.into_arrow_error(input, precision, scale))
}

/// Like [`float_to_decimal`], but returns `None` on failure.
/// With valid precision and scale, conversion failures do not allocate an error message.
///
/// ```
/// use arrow_array::types::Decimal32Type;
/// use arrow_cast::cast::float_to_decimal_opt;
///
/// assert_eq!(float_to_decimal_opt::<Decimal32Type>(12.345, 5, 2), Some(1235));
/// assert_eq!(float_to_decimal_opt::<Decimal32Type>(12345.678, 5, 2), None);
/// ```
pub fn float_to_decimal_opt<D>(input: f64, precision: u8, scale: i8) -> Option<D::Native>
where
    D: DecimalType,
    D::Native: DecimalCast,
{
    validate_decimal_precision_and_scale::<D>(precision, scale).ok()?;
    float_to_decimal_checked::<D>(input, 10_f64.powi(scale as i32), precision).ok()
}

// Keep failure reporting allocation-free for scalar Option and safe array casts.
enum FloatToDecimalError<D: DecimalType> {
    NativeOverflow,
    PrecisionOverflow(D::Native),
}

impl<D: DecimalType> FloatToDecimalError<D> {
    fn into_arrow_error(self, input: impl std::fmt::Debug, precision: u8, scale: i8) -> ArrowError {
        match self {
            Self::NativeOverflow => ArrowError::CastError(format!(
                "Cannot cast to {}({}, {}). Overflowing on {:?}",
                D::PREFIX,
                precision,
                scale,
                input
            )),
            Self::PrecisionOverflow(value) => {
                D::validate_decimal_precision(value, precision, scale).unwrap_err()
            }
        }
    }
}

// `mul` is precomputed once for array casts. Precision must already be validated.
#[inline]
fn float_to_decimal_checked<D>(
    input: f64,
    mul: f64,
    precision: u8,
) -> Result<D::Native, FloatToDecimalError<D>>
where
    D: DecimalType,
    D::Native: DecimalCast,
{
    let value =
        D::Native::from_f64((mul * input).round()).ok_or(FloatToDecimalError::NativeOverflow)?;
    if D::is_valid_decimal_precision(value, precision) {
        Ok(value)
    } else {
        Err(FloatToDecimalError::PrecisionOverflow(value))
    }
}

/// Cast a single floating point value to a decimal native with the given multiple.
/// Returns `None` if the scaled and rounded value does not fit the native integer
/// type. The caller must separately validate the decimal precision.
#[deprecated(since = "60.0.0", note = "Use `float_to_decimal` instead")]
#[inline(always)]
pub fn single_float_to_decimal<D>(input: f64, mul: f64) -> Option<D::Native>
where
    D: DecimalType + ArrowPrimitiveType,
    <D as ArrowPrimitiveType>::Native: DecimalCast,
{
    D::Native::from_f64((mul * input).round())
}

pub(crate) fn cast_decimal_to_integer<D, T>(
    array: &dyn Array,
    scale: i8,
    cast_options: &CastContext,
) -> Result<ArrayRef, ArrowError>
where
    T: ArrowPrimitiveType,
    <T as ArrowPrimitiveType>::Native: NumCast,
    D: DecimalType + ArrowPrimitiveType,
    <D as ArrowPrimitiveType>::Native: ToPrimitive,
{
    let array = array.as_primitive::<D>();
    if let Some(conversion) = &cast_options.conversion {
        return conversion_decimal_to_integer::<D, T>(
            array,
            D::Native::usize_as(10),
            scale,
            conversion,
        );
    }

    // div is always > 0, so div_wrapping(div) can never overflow/panic
    let div: D::Native = D::Native::usize_as(10)
        .pow_checked(scale.unsigned_abs() as u32)
        .map_err(|_| {
            ArrowError::CastError(format!(
                "Cannot cast to {:?}. The scale {} causes overflow.",
                D::PREFIX,
                scale,
            ))
        })?;

    let mut value_builder = PrimitiveBuilder::<T>::with_capacity(array.len());

    if scale < 0 {
        match cast_options.safe {
            true => {
                for i in 0..array.len() {
                    if array.is_null(i) {
                        value_builder.append_null();
                    } else {
                        let v = array
                            .value(i)
                            .mul_checked(div)
                            .ok()
                            .and_then(<T::Native as NumCast>::from::<D::Native>);
                        value_builder.append_option(v);
                    }
                }
            }
            false => {
                for i in 0..array.len() {
                    if array.is_null(i) {
                        value_builder.append_null();
                    } else {
                        let v = array.value(i).mul_checked(div)?;

                        let value =
                            <T::Native as NumCast>::from::<D::Native>(v).ok_or_else(|| {
                                ArrowError::CastError(format!(
                                    "value of {:?} is out of range {}",
                                    v,
                                    T::DATA_TYPE
                                ))
                            })?;

                        value_builder.append_value(value);
                    }
                }
            }
        }
    } else {
        match cast_options.safe {
            true => {
                for i in 0..array.len() {
                    if array.is_null(i) {
                        value_builder.append_null();
                    } else {
                        let v = array.value(i).div_wrapping(div);
                        let v = <T::Native as NumCast>::from(v);
                        value_builder.append_option(v);
                    }
                }
            }
            false => {
                for i in 0..array.len() {
                    if array.is_null(i) {
                        value_builder.append_null();
                    } else {
                        let v = array.value(i).div_wrapping(div);

                        let value =
                            <T::Native as NumCast>::from::<D::Native>(v).ok_or_else(|| {
                                ArrowError::CastError(format!(
                                    "value of {:?} is out of range {}",
                                    v,
                                    T::DATA_TYPE
                                ))
                            })?;

                        value_builder.append_value(value);
                    }
                }
            }
        }
    }
    Ok(Arc::new(value_builder.finish()))
}

/// A decimal native type whose wrapping arithmetic Arrow C++ uses as the
/// working width of a decimal to decimal conversion.
pub(crate) trait WrappingDecimal: ArrowNativeTypeOp {
    /// The largest power of ten the width holds. Every value of the width
    /// has fewer digits than ten to one more than this.
    const MAX_DIGITS: u32;
    /// The value, sign extended.
    fn widen(self) -> i256;
    /// The low bits of `value`.
    fn wrap(value: i256) -> Self;
    /// Arrow C++ `FitsInPrecision` against `bound`, ten to the precision:
    /// the magnitude below the bound, where Decimal32 and Decimal64 refuse
    /// their minimum and Decimal128 and Decimal256 negate it, wrapping.
    fn fits(self, bound: Self) -> bool {
        let magnitude = if self.is_lt(Self::ZERO) {
            self.neg_wrapping()
        } else {
            self
        };
        magnitude.is_lt(bound)
    }
}

impl WrappingDecimal for i32 {
    const MAX_DIGITS: u32 = 9;
    fn widen(self) -> i256 {
        i256::from_i128(self as i128)
    }
    fn wrap(value: i256) -> Self {
        value.as_i128() as i32
    }
    fn fits(self, bound: Self) -> bool {
        self != i32::MIN && self.abs() < bound
    }
}

impl WrappingDecimal for i64 {
    const MAX_DIGITS: u32 = 18;
    fn widen(self) -> i256 {
        i256::from_i128(self as i128)
    }
    fn wrap(value: i256) -> Self {
        value.as_i128() as i64
    }
    fn fits(self, bound: Self) -> bool {
        self != i64::MIN && self.abs() < bound
    }
}

impl WrappingDecimal for i128 {
    const MAX_DIGITS: u32 = 38;
    fn widen(self) -> i256 {
        i256::from_i128(self)
    }
    fn wrap(value: i256) -> Self {
        value.as_i128()
    }
}

impl WrappingDecimal for i256 {
    const MAX_DIGITS: u32 = 76;
    fn widen(self) -> i256 {
        self
    }
    fn wrap(value: i256) -> Self {
        value
    }
}

/// Converts decimals to the decimal type `to_type` as Arrow C++ does.
///
/// Arrow C++ computes in a working width chosen by the pair of types: the
/// target width for Decimal32 and Decimal256 targets, the wider of the two
/// otherwise. An input wider than the working width keeps its low bits, and
/// the result keeps the low bits of the working value. Without
/// `allow_decimal_truncate` a value that loses digits when rescaled or does
/// not fit the target precision is refused; with it the value is rescaled
/// with wrapping multiplication or truncating division.
///
/// # Errors
///
/// Returns [`ArrowError::CastError`] for the first value refused.
pub(crate) fn conversion_decimal_to_decimal(
    array: &dyn Array,
    to_type: &DataType,
    cast_options: &CastContext,
) -> Result<ArrayRef, ArrowError> {
    use DataType::*;
    let conversion = cast_options
        .conversion
        .as_ref()
        .expect("the dispatcher routes only conversion casts here");
    match (array.data_type(), to_type) {
        (_, Decimal256(p, s)) => rescale_from::<Decimal256Type, i256>(array, *p, *s, conversion),
        (_, Decimal32(p, s)) => rescale_from::<Decimal32Type, i32>(array, *p, *s, conversion),
        (Decimal32(..) | Decimal64(..), Decimal64(p, s)) => {
            rescale_from::<Decimal64Type, i64>(array, *p, *s, conversion)
        }
        (Decimal128(..), Decimal64(p, s)) => {
            rescale_from::<Decimal64Type, i128>(array, *p, *s, conversion)
        }
        (Decimal256(..), Decimal64(p, s)) => {
            rescale_from::<Decimal64Type, i256>(array, *p, *s, conversion)
        }
        (Decimal256(..), Decimal128(p, s)) => {
            rescale_from::<Decimal128Type, i256>(array, *p, *s, conversion)
        }
        (_, Decimal128(p, s)) => rescale_from::<Decimal128Type, i128>(array, *p, *s, conversion),
        _ => unreachable!("the dispatcher routes only decimal to decimal casts here"),
    }
}

fn rescale_from<O, W>(
    array: &dyn Array,
    precision: u8,
    scale: i8,
    conversion: &ConversionOptions,
) -> Result<ArrayRef, ArrowError>
where
    O: DecimalType,
    O::Native: WrappingDecimal,
    W: WrappingDecimal,
{
    match array.data_type() {
        DataType::Decimal32(_, s) => {
            rescale::<Decimal32Type, O, W>(array.as_primitive(), *s, precision, scale, conversion)
        }
        DataType::Decimal64(_, s) => {
            rescale::<Decimal64Type, O, W>(array.as_primitive(), *s, precision, scale, conversion)
        }
        DataType::Decimal128(_, s) => {
            rescale::<Decimal128Type, O, W>(array.as_primitive(), *s, precision, scale, conversion)
        }
        DataType::Decimal256(_, s) => {
            rescale::<Decimal256Type, O, W>(array.as_primitive(), *s, precision, scale, conversion)
        }
        other => unreachable!("{other} is not a decimal type"),
    }
}

fn rescale<I, O, W>(
    array: &PrimitiveArray<I>,
    in_scale: i8,
    precision: u8,
    scale: i8,
    conversion: &ConversionOptions,
) -> Result<ArrayRef, ArrowError>
where
    I: DecimalType,
    I::Native: WrappingDecimal,
    O: DecimalType,
    O::Native: WrappingDecimal,
    W: WrappingDecimal,
{
    let ten = W::wrap(i256::from_i128(10));
    let delta = scale as i32 - in_scale as i32;
    let multiplier = ten.pow_wrapping(delta.unsigned_abs());
    let bound = ten.pow_wrapping(precision as u32);
    let result = array.try_unary::<_, O, _>(|v| {
        let v = W::wrap(v.widen());
        let v = if conversion.allow_decimal_truncate {
            truncating_rescale(v, delta, multiplier)
        } else {
            checked_rescale(
                v,
                delta,
                multiplier,
                bound,
                in_scale as i32,
                scale,
                precision,
            )?
        };
        Ok::<_, ArrowError>(O::Native::wrap(v.widen()))
    })?;
    Ok(Arc::new(result.with_precision_and_scale(precision, scale)?))
}

/// Arrow C++ `Rescale` without a data loss check: `v` multiplied or divided
/// by `multiplier`, ten to the power of `|delta|`, wrapping. A division by
/// more digits than the width holds, which Arrow C++ leaves undefined, is
/// zero.
fn truncating_rescale<W: WrappingDecimal>(v: W, delta: i32, multiplier: W) -> W {
    if delta > 0 {
        v.mul_wrapping(multiplier)
    } else if delta.unsigned_abs() > W::MAX_DIGITS {
        W::ZERO
    } else {
        v.div_wrapping(multiplier)
    }
}

/// Arrow C++ `Rescale` followed by `FitsInPrecision`: `v` multiplied or
/// divided by `multiplier`, ten to the power of `|delta|`, refused when that
/// loses digits or wraps, or when the result is not below `bound`, ten to the
/// power of `precision`.
///
/// # Errors
///
/// Returns [`ArrowError::CastError`] for a value that loses digits or does not
/// fit `precision`.
fn checked_rescale<W: WrappingDecimal>(
    v: W,
    delta: i32,
    multiplier: W,
    bound: W,
    in_scale: i32,
    scale: i8,
    precision: u8,
) -> Result<W, ArrowError> {
    let rescaled = if delta.unsigned_abs() > W::MAX_DIGITS {
        // Arrow C++ reads past its power of ten table here. No value of the
        // width keeps its digits, so only zero rescales.
        (v == W::ZERO).then_some(v)
    } else if delta < 0 {
        (v.mod_wrapping(multiplier) == W::ZERO).then(|| v.div_wrapping(multiplier))
    } else {
        let product = v.mul_wrapping(multiplier);
        let overflowed = if v.is_lt(W::ZERO) {
            product.is_gt(v)
        } else {
            product.is_lt(v)
        };
        (!overflowed).then_some(product)
    };
    let rescaled = rescaled.ok_or_else(|| {
        ArrowError::CastError(format!(
            "Rescaling decimal value {v:?} from scale {in_scale} to scale {scale} would cause data loss"
        ))
    })?;
    if !rescaled.fits(bound) {
        return Err(ArrowError::CastError(format!(
            "Decimal value {rescaled:?} does not fit in precision {precision}"
        )));
    }
    Ok(rescaled)
}

/// Parses strings and binary values to the decimal type `D` as Arrow C++
/// `Decimal*::FromString` and its cast kernel do: an optional sign, digits
/// with an optional fraction, and an optional exponent, accumulated with
/// wrapping in the width of `D` (refused beyond the signed range for Decimal32
/// and Decimal64), then rescaled to `scale`. Without `allow_decimal_truncate`
/// a value that loses digits or does not fit `precision` is refused; with it
/// the value is rescaled with wrapping multiplication or truncating division.
///
/// # Errors
///
/// Returns [`ArrowError::CastError`] for the first value refused.
pub(crate) fn conversion_parse_decimal<D>(
    array: &dyn Array,
    precision: u8,
    scale: i8,
    conversion: &ConversionOptions,
) -> Result<ArrayRef, ArrowError>
where
    D: DecimalType,
    D::Native: WrappingDecimal,
{
    let ten = D::Native::usize_as(10);
    let bound = ten.pow_wrapping(precision as u32);
    let narrow = D::BYTE_LENGTH <= 8;
    let parse = |text: &[u8]| -> Result<D::Native, ArrowError> {
        let invalid = || {
            ArrowError::CastError(format!(
                "The string '{}' is not a valid {} number",
                String::from_utf8_lossy(text),
                D::PREFIX
            ))
        };
        let (negative, rest) = match text.first() {
            Some(b'-') => (true, &text[1..]),
            Some(b'+') => (false, &text[1..]),
            Some(_) => (false, text),
            None => return Err(invalid()),
        };
        let digits_run = |s: &[u8]| s.iter().take_while(|c| c.is_ascii_digit()).count();
        let whole = digits_run(rest);
        let (whole_digits, mut rest) = rest.split_at(whole);
        let mut fraction_digits: &[u8] = &[];
        let mut exponent = 0;
        if !rest.is_empty() {
            if rest[0] == b'.' {
                let fraction = digits_run(&rest[1..]);
                fraction_digits = &rest[1..1 + fraction];
                rest = &rest[1 + fraction..];
            }
            if whole_digits.is_empty() && fraction_digits.is_empty() {
                return Err(invalid());
            }
            if !rest.is_empty() {
                if rest[0] != b'e' && rest[0] != b'E' {
                    return Err(invalid());
                }
                let mut digits = &rest[1..];
                if digits.first() == Some(&b'+') {
                    digits = &digits[1..];
                }
                exponent = parse_cpp_integer::<i32>(digits).ok_or_else(invalid)?;
            }
        } else if whole_digits.is_empty() {
            return Err(invalid());
        }
        let digits = whole_digits.iter().chain(fraction_digits);
        let mut value = if narrow {
            let wide = digits.fold(0u64, |v, d| {
                v.wrapping_mul(10).wrapping_add((d - b'0') as u64)
            });
            let max = D::Native::MAX_TOTAL_ORDER.as_usize() as u64;
            if wide > max {
                return Err(ArrowError::CastError(format!(
                    "The string '{}' cannot be represented as {}",
                    String::from_utf8_lossy(text),
                    D::PREFIX
                )));
            }
            D::Native::usize_as(wide as usize)
        } else {
            digits.fold(D::Native::ZERO, |v, d| {
                v.mul_wrapping(ten)
                    .add_wrapping(D::Native::usize_as((d - b'0') as usize))
            })
        };
        if negative {
            value = value.neg_wrapping();
        }
        // Arrow C++ computes the scale in 32 bits, which wraps.
        let mut parsed_scale = (fraction_digits.len() as i32).wrapping_sub(exponent);
        if parsed_scale < 0 {
            if parsed_scale < -(D::MAX_SCALE as i32) {
                return Err(ArrowError::CastError(format!(
                    "The string '{}' cannot be represented as {}",
                    String::from_utf8_lossy(text),
                    D::PREFIX
                )));
            }
            value = value.mul_wrapping(ten.pow_wrapping((-parsed_scale) as u32));
            parsed_scale = 0;
        }
        let delta = scale as i64 - parsed_scale as i64;
        // A delta beyond 32 bits is beyond every width, as its clamp is.
        let delta = delta.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        let multiplier = ten.pow_wrapping(delta.unsigned_abs());
        if conversion.allow_decimal_truncate {
            Ok(truncating_rescale(value, delta, multiplier))
        } else {
            checked_rescale(
                value,
                delta,
                multiplier,
                bound,
                parsed_scale,
                scale,
                precision,
            )
        }
    };
    let result = byte_values(array)
        .map(|value| value.map(parse).transpose())
        .collect::<Result<PrimitiveArray<D>, _>>()?;
    Ok(Arc::new(result.with_precision_and_scale(precision, scale)?))
}

/// Converts decimals to integers as Arrow C++ does.
///
/// Without `allow_decimal_truncate` a value is rescaled to scale zero and
/// refused when that loses digits or overflows; with it a positive scale
/// divides the fraction away and a negative scale multiplies with wrapping.
/// The integer is then refused outside the target range unless
/// `allow_int_overflow`, which keeps its low bits instead.
///
/// # Errors
///
/// Returns [`ArrowError::CastError`] for the first value that loses digits or
/// does not fit the target.
fn conversion_decimal_to_integer<D, T>(
    array: &PrimitiveArray<D>,
    base: D::Native,
    scale: i8,
    conversion: &ConversionOptions,
) -> Result<ArrayRef, ArrowError>
where
    T: ArrowPrimitiveType,
    T::Native: NumCast,
    D: DecimalType + ArrowPrimitiveType,
    D::Native: ToPrimitive,
{
    let multiplier = base.pow_wrapping(scale.unsigned_abs() as u32);
    let rescale = |v: D::Native| -> Result<D::Native, ArrowError> {
        let lost = || {
            ArrowError::CastError(format!(
                "Rescaling decimal value {v:?} with scale {scale} would cause data loss"
            ))
        };
        if scale > 0 {
            let whole = v.div_wrapping(multiplier);
            if !conversion.allow_decimal_truncate && v.mod_wrapping(multiplier) != D::Native::ZERO {
                return Err(lost());
            }
            Ok(whole)
        } else {
            let whole = v.mul_wrapping(multiplier);
            let overflowed = if v.is_lt(D::Native::ZERO) {
                whole.is_gt(v)
            } else {
                whole.is_lt(v)
            };
            if !conversion.allow_decimal_truncate && overflowed {
                return Err(lost());
            }
            Ok(whole)
        }
    };
    // Arrow C++ narrows the target bounds to a 32 or 64 bit decimal's width.
    // A maximum that does not fit wraps to -1 and its minimum to 0, so the
    // range is empty and every value is out of bounds.
    let target_width = T::Native::get_byte_width();
    let bounds_wrap = D::BYTE_LENGTH <= 8
        && (target_width > D::BYTE_LENGTH
            || (target_width == D::BYTE_LENGTH && T::DATA_TYPE.is_unsigned_integer()));
    let refuse_all = bounds_wrap && !conversion.allow_int_overflow;
    let result = array.try_unary::<_, T, _>(|v| {
        let whole = rescale(v)?;
        if refuse_all {
            return Err(ArrowError::CastError(format!(
                "Integer value {whole:?} out of bounds of {}",
                T::DATA_TYPE
            )));
        }
        match <T::Native as NumCast>::from::<D::Native>(whole) {
            Some(value) => Ok(value),
            None if conversion.allow_int_overflow => Ok(T::Native::usize_as(whole.as_usize())),
            None => Err(ArrowError::CastError(format!(
                "Integer value {whole:?} not in range of {}",
                T::DATA_TYPE
            ))),
        }
    })?;
    Ok(Arc::new(result))
}

/// Cast a decimal array to a floating point array.
///
/// Conversion is lossy and follows standard floating point semantics. Values
/// that exceed the representable range become `INFINITY` or `-INFINITY` without
/// returning an error.
pub(crate) fn cast_decimal_to_float<D: DecimalType, T: ArrowPrimitiveType, F>(
    array: &dyn Array,
    op: F,
) -> Result<ArrayRef, ArrowError>
where
    F: Fn(D::Native) -> T::Native,
{
    let array = array.as_primitive::<D>();
    let array = array.unary::<_, T>(op);
    Ok(Arc::new(array))
}

/// Convert an integer to a decimal native value without wrapping.
///
/// `AsPrimitive` / `as` silently truncates when the source is wider than `M`
/// (for example `5_000_000_000i64 as i32`). All integer sources fit in `i128`
/// losslessly, which [`DecimalCast`] then converts to the decimal native type
/// with a range check. For types that always fit (e.g. `i64` to `Decimal128`) this
/// should get optimized to being equivalent to `i64 as i128`.
fn integer_to_decimal_native<I, M>(value: I) -> Option<M>
where
    I: Into<i128>,
    M: DecimalCast,
{
    M::from_decimal(value.into())
}

/// Returns true if every value of `array` has at most `digits` decimal digits.
///
/// If the source type cannot hold that many digits, every value fits;
/// otherwise the data is scanned, including null slots, since `unary`
/// converts those as well.
fn integers_fit_digits<T>(array: &PrimitiveArray<T>, digits: u32) -> bool
where
    T: ArrowPrimitiveType,
    T::Native: ArrowNativeTypeOp,
{
    let Ok(bound) = T::Native::usize_as(10).pow_checked(digits) else {
        // The type's maximum is below the bound, and its minimum, one larger
        // in magnitude, is a power of two that no power of ten can equal.
        return true;
    };
    let hi = bound.sub_wrapping(T::Native::ONE);
    // Unsigned types have no negative values to bound.
    let lo = T::Native::ZERO.sub_checked(hi).unwrap_or(T::Native::ZERO);

    // The scan works in chunks, so an array that does not fit is rejected after
    // its first failing chunk. Each chunk is checked without branching, so it
    // vectorizes.
    array
        .values()
        .chunks(64)
        .all(|chunk| chunk.iter().fold(true, |ok, &v| ok & (v >= lo) & (v <= hi)))
}

fn cast_integer_to_decimal<
    T: ArrowPrimitiveType,
    D: DecimalType + ArrowPrimitiveType<Native = M>,
    M,
>(
    array: &PrimitiveArray<T>,
    precision: u8,
    scale: i8,
    cast_options: &CastContext,
) -> Result<ArrayRef, ArrowError>
where
    <T as ArrowPrimitiveType>::Native: ArrowNativeTypeOp + Into<i128>,
    M: ArrowNativeTypeOp + DecimalCast,
{
    if cast_options.conversion.is_some() {
        // Arrow C++ refuses a target that cannot hold every value of the
        // source type, so no value can then fail to convert.
        if scale < 0 {
            return Err(ArrowError::CastError(format!(
                "Cannot cast {} to {}({precision}, {scale}): scale must be non-negative",
                T::DATA_TYPE,
                D::PREFIX
            )));
        }
        let digits = match T::DATA_TYPE {
            DataType::Int8 | DataType::UInt8 => 3,
            DataType::Int16 | DataType::UInt16 => 5,
            DataType::Int32 | DataType::UInt32 => 10,
            DataType::Int64 => 19,
            _ => 20,
        } + scale as u8;
        if precision < digits {
            return Err(ArrowError::CastError(format!(
                "Cannot cast {} to {}({precision}, {scale}): precision must be at least {digits}",
                T::DATA_TYPE,
                D::PREFIX
            )));
        }
        let factor = M::usize_as(10).pow_wrapping(scale as u32);
        let array = array.try_unary::<_, D, _>(|v| {
            integer_to_decimal_native::<_, M>(v)
                .map(|v| v.mul_wrapping(factor))
                .ok_or_else(|| {
                    ArrowError::CastError(format!(
                        "Cannot cast to {}({precision}, {scale}). Overflowing on {v:?}",
                        D::PREFIX,
                    ))
                })
        })?;
        return Ok(Arc::new(array.with_precision_and_scale(precision, scale)?));
    }
    let overflow = |v: T::Native| {
        ArrowError::CastError(format!(
            "Cannot cast to {}({precision}, {scale}). Overflowing on {v:?}",
            D::PREFIX,
        ))
    };

    // An invalid precision or scale would let the bound below admit values the
    // decimal native type cannot hold, so reject it before choosing a kernel.
    validate_decimal_precision_and_scale::<D>(precision, scale)?;

    // Scan for values that don't fit in the target type before choosing a
    // kernel: in the common case that all values fit, the cast is infallible
    // and we can use the `unary` kernel, which is very fast. Empirically, the
    // cost of doing the out-of-range scan is small relative to the win from
    // using a faster kernel.
    //
    // A value fits when it has at most `precision - scale` decimal digits: a
    // nonnegative scale appends that many trailing zeros, and a negative scale
    // removes digits first. Validation guarantees the difference is not
    // negative.
    let digits = (precision as i32 - scale as i32) as u32;
    let all_fit = integers_fit_digits(array, digits);

    let array = if scale < 0 {
        // Compute the scale factor once in the source type. Scaling before the
        // checked conversion permits values that only fit the decimal native
        // type after scaling.
        //
        // scale_factor is always > 0, so div_wrapping(scale_factor) can never
        // overflow/panic
        let scale_factor = T::Native::usize_as(10)
            .pow_checked(scale.unsigned_abs() as u32)
            .ok();

        match (scale_factor, cast_options.safe) {
            (Some(scale_factor), _) if all_fit => array.unary::<_, D>(|v| {
                integer_to_decimal_native::<_, M>(v.div_wrapping(scale_factor))
                    .expect("value fits the decimal")
            }),
            (Some(scale_factor), true) => array.unary_opt::<_, D>(|v| {
                let v = integer_to_decimal_native::<_, M>(v.div_wrapping(scale_factor))?;
                (D::is_valid_decimal_precision(v, precision)).then_some(v)
            }),
            (Some(scale_factor), false) => array.try_unary::<_, D, _>(|v| {
                let v = integer_to_decimal_native::<_, M>(v.div_wrapping(scale_factor))
                    .ok_or_else(|| overflow(v))?;
                D::validate_decimal_precision(v, precision, scale).map(|()| v)
            })?,
            // A scale factor that overflows the source type is larger than all
            // source values, so integer division produces zero.
            //
            // For a well formed decimal scale, this path should never be reachable.
            (None, _) => array.unary::<_, D>(|_| M::ZERO),
        }
    } else {
        let scale_factor = M::usize_as(10)
            .pow_checked(scale.unsigned_abs() as u32)
            .map_err(|_| {
                ArrowError::CastError(format!(
                    "Cannot cast to {:?}({}, {}). The scale causes overflow.",
                    D::PREFIX,
                    precision,
                    scale,
                ))
            })?;

        if all_fit {
            array.unary::<_, D>(|v| {
                integer_to_decimal_native::<_, M>(v)
                    .expect("value fits the decimal")
                    .mul_wrapping(scale_factor)
            })
        } else if cast_options.safe {
            array.unary_opt::<_, D>(|v| {
                let v = integer_to_decimal_native::<_, M>(v)
                    .and_then(|v| v.mul_checked(scale_factor).ok())?;
                (D::is_valid_decimal_precision(v, precision)).then_some(v)
            })
        } else {
            array.try_unary::<_, D, _>(|v| {
                let v = integer_to_decimal_native::<_, M>(v)
                    .ok_or_else(|| overflow(v))
                    .and_then(|v| v.mul_checked(scale_factor))?;
                D::validate_decimal_precision(v, precision, scale).map(|()| v)
            })?
        }
    };

    Ok(Arc::new(array.with_precision_and_scale(precision, scale)?))
}

pub(crate) fn cast_from_decimal<D, F>(
    array: &dyn Array,
    scale: &i8,
    from_type: &DataType,
    to_type: &DataType,
    as_float: F,
    cast_options: &CastContext,
) -> Result<ArrayRef, ArrowError>
where
    D: DecimalType + ArrowPrimitiveType,
    <D as ArrowPrimitiveType>::Native: ToPrimitive + CppToReal,
    F: Fn(D::Native) -> f64,
{
    use DataType::*;
    // cast decimal to other type
    match to_type {
        Float32 if cast_options.conversion.is_some() => {
            Ok(conversion_decimal_to_real::<D, Float32Type>(array, *scale))
        }
        Float64 if cast_options.conversion.is_some() => {
            Ok(conversion_decimal_to_real::<D, Float64Type>(array, *scale))
        }
        UInt8 => cast_decimal_to_integer::<D, UInt8Type>(array, *scale, cast_options),
        UInt16 => cast_decimal_to_integer::<D, UInt16Type>(array, *scale, cast_options),
        UInt32 => cast_decimal_to_integer::<D, UInt32Type>(array, *scale, cast_options),
        UInt64 => cast_decimal_to_integer::<D, UInt64Type>(array, *scale, cast_options),
        Int8 => cast_decimal_to_integer::<D, Int8Type>(array, *scale, cast_options),
        Int16 => cast_decimal_to_integer::<D, Int16Type>(array, *scale, cast_options),
        Int32 => cast_decimal_to_integer::<D, Int32Type>(array, *scale, cast_options),
        Int64 => cast_decimal_to_integer::<D, Int64Type>(array, *scale, cast_options),
        Float16 => cast_decimal_to_float::<D, Float16Type, _>(array, |x| {
            half::f16::from_f64(single_decimal_to_float_lossy::<D, F>(
                &as_float,
                x,
                <i32 as From<i8>>::from(*scale),
            ))
        }),
        Float32 => cast_decimal_to_f32::<D, F>(array, &as_float, *scale),
        Float64 => cast_decimal_to_f64::<D, F>(array, &as_float, *scale),
        Utf8View => value_to_string_view(array, cast_options),
        Utf8 => value_to_string::<i32>(array, cast_options),
        LargeUtf8 => value_to_string::<i64>(array, cast_options),
        Null => Ok(new_null_array(to_type, array.len())),
        _ => Err(ArrowError::InvalidArgumentError(format!(
            "Casting from {from_type} to {to_type} not supported"
        ))),
    }
}

pub(crate) fn cast_to_decimal<D, M>(
    array: &dyn Array,
    precision: &u8,
    scale: &i8,
    from_type: &DataType,
    to_type: &DataType,
    cast_options: &CastContext,
) -> Result<ArrayRef, ArrowError>
where
    D: DecimalType + ArrowPrimitiveType<Native = M>,
    M: ArrowNativeTypeOp + DecimalCast + WrappingDecimal,
{
    use DataType::*;
    // cast data to decimal
    match from_type {
        UInt8 => cast_integer_to_decimal::<_, D, M>(
            array.as_primitive::<UInt8Type>(),
            *precision,
            *scale,
            cast_options,
        ),
        UInt16 => cast_integer_to_decimal::<_, D, _>(
            array.as_primitive::<UInt16Type>(),
            *precision,
            *scale,
            cast_options,
        ),
        UInt32 => cast_integer_to_decimal::<_, D, _>(
            array.as_primitive::<UInt32Type>(),
            *precision,
            *scale,
            cast_options,
        ),
        UInt64 => cast_integer_to_decimal::<_, D, _>(
            array.as_primitive::<UInt64Type>(),
            *precision,
            *scale,
            cast_options,
        ),
        Int8 => cast_integer_to_decimal::<_, D, _>(
            array.as_primitive::<Int8Type>(),
            *precision,
            *scale,
            cast_options,
        ),
        Int16 => cast_integer_to_decimal::<_, D, _>(
            array.as_primitive::<Int16Type>(),
            *precision,
            *scale,
            cast_options,
        ),
        Int32 => cast_integer_to_decimal::<_, D, _>(
            array.as_primitive::<Int32Type>(),
            *precision,
            *scale,
            cast_options,
        ),
        Int64 => cast_integer_to_decimal::<_, D, _>(
            array.as_primitive::<Int64Type>(),
            *precision,
            *scale,
            cast_options,
        ),
        Float16 => cast_floating_point_to_decimal::<_, D>(
            array.as_primitive::<Float16Type>(),
            *precision,
            *scale,
            cast_options,
        ),
        Float32 if cast_options.conversion.is_some() => {
            conversion_real_to_decimal::<Float32Type, D>(
                array.as_primitive::<Float32Type>(),
                *precision,
                *scale,
                cast_options
                    .conversion
                    .as_ref()
                    .expect("guarded by the match arm"),
            )
        }
        Float32 => cast_floating_point_to_decimal::<_, D>(
            array.as_primitive::<Float32Type>(),
            *precision,
            *scale,
            cast_options,
        ),
        Float64 if cast_options.conversion.is_some() => {
            conversion_real_to_decimal::<Float64Type, D>(
                array.as_primitive::<Float64Type>(),
                *precision,
                *scale,
                cast_options
                    .conversion
                    .as_ref()
                    .expect("guarded by the match arm"),
            )
        }
        Float64 => cast_floating_point_to_decimal::<_, D>(
            array.as_primitive::<Float64Type>(),
            *precision,
            *scale,
            cast_options,
        ),
        Utf8View | Utf8 => {
            cast_string_to_decimal::<D, i32>(array, *precision, *scale, cast_options)
        }
        LargeUtf8 => cast_string_to_decimal::<D, i64>(array, *precision, *scale, cast_options),
        Null => Ok(new_null_array(to_type, array.len())),
        _ => Err(ArrowError::InvalidArgumentError(format!(
            "Casting from {from_type} to {to_type} not supported"
        ))),
    }
}

/// A floating point type Arrow C++ converts to decimals with `FromReal` and
/// from decimals with `ToReal`.
pub(crate) trait CppReal:
    ArrowNativeType
    + PartialOrd
    + std::ops::Add<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Neg<Output = Self>
{
    /// Bits of the significand, including the implicit bit.
    const MANTISSA_BITS: i32;
    /// `ceil(log10(2 ^ MANTISSA_BITS))`.
    const MANTISSA_DIGITS: i32;
    /// `10 ^ exp`, correctly rounded, as Arrow C++ tabulates it.
    fn power_of_ten(exp: i32) -> Self;
    /// The value rounded to an integer, half to even.
    fn nearbyint(self) -> Self;
    /// The value, exactly.
    fn widen(self) -> f64;
    /// The integer, rounded to nearest.
    fn from_i64(x: i64) -> Self;
    /// The integer, rounded to nearest.
    fn from_u64(x: u64) -> Self;
    /// `x * 2^64`, `x * 2^128` and `x * 2^192` as Arrow C++ `RealTraits`
    /// computes them; for `f32` the latter two are infinite unless `x` is 0.
    fn two_to(x: Self, exp: i32) -> Self;
}

/// `10 ^ exp` as Arrow C++ `LargePowerOfTen` returns it: from its table
/// within 76, otherwise by `pow`.
fn large_power_of_ten<R: CppReal + num_traits::Float>(exp: i32) -> R {
    if (-76..=76).contains(&exp) {
        R::power_of_ten(exp)
    } else {
        R::from_i64(10).powi(exp)
    }
}

impl CppReal for f32 {
    const MANTISSA_BITS: i32 = 24;
    const MANTISSA_DIGITS: i32 = 8;
    fn power_of_ten(exp: i32) -> Self {
        format!("1e{exp}")
            .parse()
            .expect("a power of ten is a valid float literal")
    }
    fn nearbyint(self) -> Self {
        self.round_ties_even()
    }
    fn widen(self) -> f64 {
        self as f64
    }
    fn from_i64(x: i64) -> Self {
        x as f32
    }
    fn from_u64(x: u64) -> Self {
        x as f32
    }
    fn two_to(x: Self, exp: i32) -> Self {
        match exp {
            64 => x * 1.8446744e19,
            _ if x == 0.0 => 0.0,
            _ => f32::INFINITY,
        }
    }
}

impl CppReal for f64 {
    const MANTISSA_BITS: i32 = 53;
    const MANTISSA_DIGITS: i32 = 16;
    fn power_of_ten(exp: i32) -> Self {
        format!("1e{exp}")
            .parse()
            .expect("a power of ten is a valid float literal")
    }
    fn nearbyint(self) -> Self {
        self.round_ties_even()
    }
    fn widen(self) -> f64 {
        self
    }
    fn from_i64(x: i64) -> Self {
        x as f64
    }
    fn from_u64(x: u64) -> Self {
        x as f64
    }
    fn two_to(x: Self, exp: i32) -> Self {
        match exp {
            64 => x * 1.8446744073709552e19,
            128 => x * 3.402823669209385e38,
            _ => x * 6.277101735386681e57,
        }
    }
}

/// A decimal native Arrow C++ converts to floating point with
/// `DecimalRealConversion::ToReal`.
pub(crate) trait CppToReal: Copy {
    /// Whether the value is negative.
    fn is_negative(self) -> bool;
    /// The negated value, wrapping.
    fn negate(self) -> Self;
    /// Whether the non-negative value is at most `max`, so that C++ does not
    /// split it into whole and fraction; Decimal256 requires less than `max`.
    fn precise(self, max: u64) -> bool;
    /// The quotient and remainder of the non-negative value by `10 ^ scale`.
    fn whole_and_fraction(self, scale: i8) -> (Self, Self);
    /// The non-negative value as C++ `ToRealPositiveNoSplit` sums it, before
    /// the power of ten.
    fn to_real<R: CppReal>(self) -> R;
}

impl CppToReal for i32 {
    fn is_negative(self) -> bool {
        self < 0
    }
    fn negate(self) -> Self {
        self.wrapping_neg()
    }
    fn precise(self, max: u64) -> bool {
        self as i64 as u64 <= max
    }
    fn whole_and_fraction(self, scale: i8) -> (Self, Self) {
        let power = 10_i32.wrapping_pow(scale as u32);
        (self.wrapping_div(power), self.wrapping_rem(power))
    }
    fn to_real<R: CppReal>(self) -> R {
        R::from_i64(self as i64)
    }
}

impl CppToReal for i64 {
    fn is_negative(self) -> bool {
        self < 0
    }
    fn negate(self) -> Self {
        self.wrapping_neg()
    }
    fn precise(self, max: u64) -> bool {
        self as u64 <= max
    }
    fn whole_and_fraction(self, scale: i8) -> (Self, Self) {
        let power = 10_i64.wrapping_pow(scale as u32);
        (self.wrapping_div(power), self.wrapping_rem(power))
    }
    fn to_real<R: CppReal>(self) -> R {
        R::from_i64(self)
    }
}

impl CppToReal for i128 {
    fn is_negative(self) -> bool {
        self < 0
    }
    fn negate(self) -> Self {
        self.wrapping_neg()
    }
    fn precise(self, max: u64) -> bool {
        (self >> 64) == 0 && self as u64 <= max
    }
    fn whole_and_fraction(self, scale: i8) -> (Self, Self) {
        let power = 10_i128.wrapping_pow(scale as u32);
        (self.wrapping_div(power), self.wrapping_rem(power))
    }
    fn to_real<R: CppReal>(self) -> R {
        R::two_to(R::from_i64((self >> 64) as i64), 64) + R::from_u64(self as u64)
    }
}

impl CppToReal for i256 {
    fn is_negative(self) -> bool {
        self < i256::ZERO
    }
    fn negate(self) -> Self {
        self.wrapping_neg()
    }
    fn precise(self, max: u64) -> bool {
        let (low, high) = self.to_parts();
        high == 0 && (low >> 64) == 0 && (low as u64) < max
    }
    fn whole_and_fraction(self, scale: i8) -> (Self, Self) {
        let power = i256::from_i128(10).wrapping_pow(scale as u32);
        (self.wrapping_div(power), self.wrapping_rem(power))
    }
    fn to_real<R: CppReal>(self) -> R {
        let (low, high) = self.to_parts();
        let parts = [
            low as u64,
            (low >> 64) as u64,
            high as u64,
            (high >> 64) as u64,
        ];
        let mut x = R::from_i64(0);
        x = x + R::two_to(R::from_u64(parts[3]), 192);
        x = x + R::two_to(R::from_u64(parts[2]), 128);
        x = x + R::two_to(R::from_u64(parts[1]), 64);
        x + R::from_u64(parts[0])
    }
}

/// Converts decimal values of `scale` to the floating point type `R` as
/// Arrow C++ `DecimalRealConversion::ToReal` does: the magnitude, multiplied
/// by `10 ^ -scale` in `R`, split into whole and fraction when it is not an
/// integer `R` holds exactly, and then signed.
pub(crate) fn conversion_decimal_to_real<D, R>(array: &dyn Array, scale: i8) -> ArrayRef
where
    D: DecimalType,
    D::Native: CppToReal,
    R: ArrowPrimitiveType,
    R::Native: CppReal + num_traits::Float,
{
    let power: R::Native = large_power_of_ten(-(scale as i32));
    let max = (1_u64 << R::Native::MANTISSA_BITS) - 1;
    let positive = |x: D::Native| -> R::Native {
        if scale <= 0 || x.precise(max) {
            return x.to_real::<R::Native>() * power;
        }
        let (whole, fraction) = x.whole_and_fraction(scale);
        whole.to_real::<R::Native>() * R::Native::from_i64(1)
            + fraction.to_real::<R::Native>() * power
    };
    let array = array.as_primitive::<D>().unary::<_, R>(|x| {
        if x.is_negative() {
            -positive(x.negate())
        } else {
            positive(x)
        }
    });
    Arc::new(array)
}

/// `ceil(log2(10 ^ k))` for `k` in `0..=76`, as Arrow C++ tabulates it.
const CEIL_LOG2_POWERS_OF_TEN: [i32; 77] = [
    0, 4, 7, 10, 14, 17, 20, 24, 27, 30, 34, 37, 40, 44, 47, 50, 54, 57, 60, 64, 67, 70, 74, 77,
    80, 84, 87, 90, 94, 97, 100, 103, 107, 110, 113, 117, 120, 123, 127, 130, 133, 137, 140, 143,
    147, 150, 153, 157, 160, 163, 167, 170, 173, 177, 180, 183, 187, 190, 193, 196, 200, 203, 206,
    210, 213, 216, 220, 223, 226, 230, 233, 236, 240, 243, 246, 250, 253,
];

/// The normalized fraction in `[0.5, 1)` and the exponent of positive finite `value`.
fn frexp(value: f64) -> (f64, i32) {
    let bits = value.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    if exponent == 0 {
        let (fraction, exponent) = frexp(value * 2f64.powi(54));
        return (fraction, exponent - 54);
    }
    let fraction = f64::from_bits((bits & !(0x7ff << 52)) | (1022 << 52));
    (fraction, exponent - 1022)
}

/// Non-negative `x` shifted right by `bits`, rounded half to even.
fn rounded_right_shift(x: i256, bits: i32) -> i256 {
    use num_traits::{WrappingShl, WrappingShr};
    if bits == 0 {
        return x;
    }
    if bits >= 256 {
        return i256::ZERO;
    }
    let quotient = x.wrapping_shr(bits as u32);
    let remainder = x.wrapping_sub(quotient.wrapping_shl(bits as u32));
    let half = i256::ONE.wrapping_shl(bits as u32 - 1);
    if remainder > half || (remainder == half && quotient.as_i128() & 1 == 1) {
        quotient.wrapping_add(i256::ONE)
    } else {
        quotient
    }
}

/// Converts floating point values to the decimal type `D` as Arrow C++
/// `Decimal*::FromReal` does: exactly, rounding half to even, through the
/// binary significand for Decimal64, Decimal128 and Decimal256 with a
/// non-negative scale, and approximately in floating point otherwise. With
/// `allow_decimal_truncate` a value that cannot be converted becomes zero.
///
/// # Errors
///
/// Returns [`ArrowError::CastError`] for the first non-finite value or value
/// that does not fit the target precision, without `allow_decimal_truncate`.
pub(crate) fn conversion_real_to_decimal<R, D>(
    array: &PrimitiveArray<R>,
    precision: u8,
    scale: i8,
    conversion: &ConversionOptions,
) -> Result<ArrayRef, ArrowError>
where
    R: ArrowPrimitiveType,
    R::Native: CppReal + std::fmt::Display,
    D: DecimalType,
    D::Native: WrappingDecimal,
{
    use num_traits::WrappingShl;
    let max_precision = D::MAX_PRECISION as i32;
    let (p, s) = (precision as i32, scale as i32);
    let narrow_approx = max_precision <= Decimal64Type::MAX_PRECISION as i32;
    let real_scale = R::Native::power_of_ten(s);
    let real_max = R::Native::power_of_ten(p);
    let limit = R::Native::power_of_ten(p - s.max(0));
    let ten = |exp: i32| i256::from_i128(10).wrapping_pow(exp as u32);
    let width = |x: i256| D::Native::wrap(x).widen();
    let max_abs = ten(p);
    let overflow = |real: R::Native| {
        ArrowError::CastError(format!(
            "Cannot convert {real} to {}({precision}, {scale}): overflow",
            D::PREFIX
        ))
    };
    let approx = |real: R::Native| -> Result<i256, ArrowError> {
        let x = if narrow_approx {
            let x = (real * real_scale).nearbyint();
            if x >= real_max {
                return Err(overflow(real));
            }
            x.widen()
        } else {
            let x = (real.widen() * f64::power_of_ten(s)).nearbyint();
            if x >= f64::power_of_ten(p) {
                return Err(overflow(real));
            }
            x
        };
        i256::from_f64(x).ok_or_else(|| overflow(real))
    };
    let from_positive = |real: R::Native| -> Result<i256, ArrowError> {
        if max_precision == Decimal32Type::MAX_PRECISION as i32 || s < 0 {
            return approx(real);
        }
        if real > limit {
            return Err(overflow(real));
        }
        let (fraction, exponent) = frexp(real.widen());
        let mantissa = (fraction * 2f64.powi(R::Native::MANTISSA_BITS)) as u64;
        let k = exponent - R::Native::MANTISSA_BITS;
        let mut x = i256::from_i128(mantissa as i128);
        if k < 0 {
            let mut right_shift_by = -k;
            let mut mul_by_ten_to = s;
            let safe = max_precision - R::Native::MANTISSA_DIGITS;
            if mul_by_ten_to <= safe {
                x = width(x.wrapping_mul(ten(mul_by_ten_to)));
                x = width(rounded_right_shift(x, right_shift_by));
            } else {
                x = width(x.wrapping_mul(ten(safe)));
                mul_by_ten_to -= safe;
                let step = (max_precision - p).max(1);
                let (mut total_exp, mut total_shift) = (0, 0);
                while mul_by_ten_to > 0 && right_shift_by > 0 {
                    let exp = mul_by_ten_to.min(step);
                    total_exp += exp;
                    let bits = right_shift_by
                        .min(CEIL_LOG2_POWERS_OF_TEN[total_exp as usize] - total_shift);
                    total_shift += bits;
                    x = width(rounded_right_shift(x, bits));
                    right_shift_by -= bits;
                    x = width(x.wrapping_mul(ten(exp)));
                    mul_by_ten_to -= exp;
                }
                if mul_by_ten_to > 0 {
                    x = width(x.wrapping_mul(ten(mul_by_ten_to)));
                }
                if right_shift_by > 0 {
                    x = width(rounded_right_shift(x, right_shift_by));
                }
            }
        } else {
            x = width(x.wrapping_mul(ten(s)));
            x = width(x.wrapping_shl(k as u32));
        }
        if x.wrapping_abs() >= max_abs {
            return Err(overflow(real));
        }
        Ok(x)
    };
    let zero = R::Native::usize_as(0);
    let from_real = |real: R::Native| -> Result<i256, ArrowError> {
        if !real.widen().is_finite() {
            Err(ArrowError::CastError(format!(
                "Cannot convert {real} to {}",
                D::PREFIX
            )))
        } else if real == zero {
            Ok(i256::ZERO)
        } else if real < zero {
            from_positive(-real).map(|x| x.wrapping_neg())
        } else {
            from_positive(real)
        }
    };
    array
        .try_unary::<_, D, _>(|real| match from_real(real) {
            Ok(x) => Ok(D::Native::wrap(x)),
            Err(_) if conversion.allow_decimal_truncate => Ok(D::Native::usize_as(0)),
            Err(error) => Err(error),
        })?
        .with_precision_and_scale(precision, scale)
        .map(|array| Arc::new(array) as ArrayRef)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_float_to_decimal() {
        fn check<D: DecimalType>()
        where
            D::Native: DecimalCast,
        {
            for (input, scale, expected) in [
                (12.345, 2, 1235),
                (-12.345, 2, -1235),
                (999.99, 2, 99999),
                (-999.99, 2, -99999),
                (99999.25, 0, 99999),
                (999992.5, -1, 99999),
                (0.0, 2, 0),
            ] {
                assert_eq!(
                    float_to_decimal_opt::<D>(input, 5, scale),
                    float_to_decimal::<D>(input, 5, scale).ok(),
                );
                assert_eq!(
                    float_to_decimal::<D>(input, 5, scale)
                        .unwrap()
                        .to_i128()
                        .unwrap(),
                    expected,
                );
            }
            for (input, scale) in [
                (12345.678, 2),
                (-12345.678, 2),
                (999.9975, 2),
                (-999.9975, 2),
                (99999.75, 0),
                (-99999.75, 0),
                (999997.5, -1),
                (-999997.5, -1),
                (f64::NAN, 0),
                (f64::INFINITY, 0),
                (f64::NEG_INFINITY, 0),
                (f64::MAX, 0),
            ] {
                assert!(float_to_decimal::<D>(input, 5, scale).is_err());
                assert!(float_to_decimal_opt::<D>(input, 5, scale).is_none());
            }
            for (precision, scale) in [(0, 0), (D::MAX_PRECISION + 1, 0), (5, 6)] {
                assert!(float_to_decimal::<D>(0.0, precision, scale).is_err());
                assert!(float_to_decimal_opt::<D>(0.0, precision, scale).is_none());
            }
        }
        check::<Decimal32Type>();
        check::<Decimal64Type>();
        check::<Decimal128Type>();
        check::<Decimal256Type>();
    }

    #[test]
    #[expect(deprecated)]
    fn test_single_float_to_decimal_preserves_native_range() {
        // Deprecation preserves acceptance of values that fit i32 but exceed
        // Decimal32's maximum precision. The new API checks that precision.
        for (input, expected) in [
            (1_000_000_000.0, 1_000_000_000),
            (-1_000_000_000.0, -1_000_000_000),
            (999_999_999.75, 1_000_000_000),
            (-999_999_999.75, -1_000_000_000),
        ] {
            assert_eq!(
                single_float_to_decimal::<Decimal32Type>(input, 1.0),
                Some(expected)
            );
            assert!(float_to_decimal::<Decimal32Type>(input, 9, 0).is_err());
        }
        assert_eq!(
            single_float_to_decimal::<Decimal32Type>(999_999_999.0, 1.0),
            Some(999_999_999),
        );
        assert_eq!(
            single_float_to_decimal::<Decimal32Type>(12.345, 100.0),
            Some(1235)
        );
        assert_eq!(
            single_float_to_decimal::<Decimal32Type>(f64::MAX, 1.0),
            None
        );
    }

    #[test]
    #[expect(deprecated)]
    fn test_parse_string_to_decimal_native() {
        assert_eq!(
            parse_string_to_decimal_native::<Decimal128Type>("123.456", 2).unwrap(),
            12346
        );
        // The value is checked against the maximum precision of the type, not
        // against any target precision
        assert_eq!(
            parse_string_to_decimal_native::<Decimal128Type>(&"9".repeat(38), 0).unwrap(),
            10_i128.pow(38) - 1
        );
        assert!(
            parse_string_to_decimal_native::<Decimal128Type>(&i128::MAX.to_string(), 0).is_err()
        );
        assert_eq!(
            parse_string_to_decimal_native::<Decimal128Type>("abc", 2)
                .unwrap_err()
                .to_string(),
            "Invalid argument error: Invalid decimal format: \"abc\""
        );
        assert_eq!(
            parse_string_to_decimal_native::<Decimal32Type>("1", 10)
                .unwrap_err()
                .to_string(),
            "Invalid argument error: Cannot convert 1 to Decimal32: Overflow"
        );
    }

    #[test]
    fn test_rescale_decimal_upscale_within_precision() {
        let result = rescale_decimal::<Decimal128Type, Decimal128Type>(
            12_345_i128, // 123.45 with scale 2
            5,
            2,
            8,
            5,
        );
        assert_eq!(result, Some(12_345_000_i128));
    }

    #[test]
    fn test_rescale_decimal_downscale_rounds_half_away_from_zero() {
        let positive = rescale_decimal::<Decimal128Type, Decimal128Type>(
            1_050_i128, // 1.050 with scale 3
            5, 3, 5, 1,
        );
        assert_eq!(positive, Some(11_i128)); // 1.1 with scale 1

        let negative = rescale_decimal::<Decimal128Type, Decimal128Type>(
            -1_050_i128, // -1.050 with scale 3
            5,
            3,
            5,
            1,
        );
        assert_eq!(negative, Some(-11_i128)); // -1.1 with scale 1
    }

    #[test]
    fn test_rescale_decimal_downscale_large_delta_returns_zero() {
        let result = rescale_decimal::<Decimal32Type, Decimal32Type>(12_345_i32, 9, 9, 9, 4);
        assert_eq!(result, Some(0_i32));
    }

    #[test]
    fn test_rescale_decimal_upscale_overflow_returns_none() {
        let result = rescale_decimal::<Decimal32Type, Decimal32Type>(9_999_i32, 4, 0, 5, 2);
        assert_eq!(result, None);
    }

    #[test]
    fn test_rescale_decimal256_extreme_scales() {
        assert_eq!(
            rescale_decimal::<Decimal256Type, Decimal256Type>(i256::ONE, 76, -76, 76, 0),
            None
        );
        assert_eq!(
            rescale_decimal::<Decimal256Type, Decimal256Type>(i256::ZERO, 76, -76, 76, 0),
            Some(i256::ZERO)
        );
        assert_eq!(
            rescale_decimal::<Decimal256Type, Decimal256Type>(i256::ONE, 76, i8::MIN, 76, 76),
            None
        );
        assert_eq!(
            rescale_decimal::<Decimal256Type, Decimal256Type>(i256::ONE, 76, 76, 76, i8::MIN),
            Some(i256::ZERO)
        );
    }

    #[test]
    fn test_rescale_decimal_invalid_input_precision_scale_returns_none() {
        let result = rescale_decimal::<Decimal128Type, Decimal128Type>(123_i128, 39, 39, 38, 38);
        assert_eq!(result, None);
    }

    #[test]
    fn test_rescale_decimal_invalid_output_precision_scale_returns_none() {
        let result = rescale_decimal::<Decimal128Type, Decimal128Type>(123_i128, 38, 38, 39, 39);
        assert_eq!(result, None);
    }
}
