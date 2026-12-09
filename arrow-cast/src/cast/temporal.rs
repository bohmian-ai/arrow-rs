// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Cast support for temporal arrays: timestamps, dates, durations,
//! intervals, and timezones.

use arrow_array::{cast::*, temporal_conversions::*, timezone::Tz, types::*, *};
use arrow_buffer::IntervalMonthDayNano;
use arrow_schema::{ArrowError, DataType, TimeUnit};
use chrono::{DateTime, NaiveTime, Offset, TimeZone};
use std::sync::Arc;

use num_traits::AsPrimitive;

use crate::local_time::resolve_local_offset;

use super::{CastOptions, ConversionOptions, time_unit_multiple, units_per_day};

/// Cast the array from interval year month to month day nano
pub(crate) fn cast_interval_year_month_to_interval_month_day_nano(
    array: &dyn Array,
    _cast_options: &CastOptions,
) -> Result<ArrayRef, ArrowError> {
    let array = array.as_primitive::<IntervalYearMonthType>();

    Ok(Arc::new(array.unary::<_, IntervalMonthDayNanoType>(|v| {
        let months = IntervalYearMonthType::to_months(v);
        IntervalMonthDayNanoType::make_value(months, 0, 0)
    })))
}

/// Cast the array from interval day time to month day nano
pub(crate) fn cast_interval_day_time_to_interval_month_day_nano(
    array: &dyn Array,
    _cast_options: &CastOptions,
) -> Result<ArrayRef, ArrowError> {
    let array = array.as_primitive::<IntervalDayTimeType>();
    let mul = 1_000_000;

    Ok(Arc::new(array.unary::<_, IntervalMonthDayNanoType>(|v| {
        let (days, ms) = IntervalDayTimeType::to_parts(v);
        IntervalMonthDayNanoType::make_value(0, days, ms as i64 * mul)
    })))
}

/// Cast the array from interval to duration
pub(crate) fn cast_month_day_nano_to_duration<D: ArrowTemporalType<Native = i64>>(
    array: &dyn Array,
    cast_options: &CastOptions,
) -> Result<ArrayRef, ArrowError> {
    let array = array.as_primitive::<IntervalMonthDayNanoType>();
    let scale = match D::DATA_TYPE {
        DataType::Duration(TimeUnit::Second) => 1_000_000_000,
        DataType::Duration(TimeUnit::Millisecond) => 1_000_000,
        DataType::Duration(TimeUnit::Microsecond) => 1_000,
        DataType::Duration(TimeUnit::Nanosecond) => 1,
        _ => unreachable!(),
    };

    if cast_options.safe {
        let iter = array.iter().map(|v| {
            let v = v?;
            (v.days == 0 && v.months == 0).then_some(v.nanoseconds / scale)
        });
        Ok(Arc::new(unsafe {
            PrimitiveArray::<D>::from_trusted_len_iter(iter)
        }))
    } else {
        let vec = array
            .iter()
            .map(|v| {
                v.map(|v| match v.days == 0 && v.months == 0 {
                    true => Ok((v.nanoseconds) / scale),
                    _ => Err(ArrowError::ComputeError(
                        "Cannot convert interval containing non-zero months or days to duration"
                            .to_string(),
                    )),
                })
                .transpose()
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Arc::new(unsafe {
            PrimitiveArray::<D>::from_trusted_len_iter(vec.iter())
        }))
    }
}

/// Cast the array from duration and interval
pub(crate) fn cast_duration_to_interval<D: ArrowTemporalType<Native = i64>>(
    array: &dyn Array,
    cast_options: &CastOptions,
) -> Result<ArrayRef, ArrowError> {
    let array = array.as_primitive::<D>();

    let scale = match array.data_type() {
        DataType::Duration(TimeUnit::Second) => 1_000_000_000,
        DataType::Duration(TimeUnit::Millisecond) => 1_000_000,
        DataType::Duration(TimeUnit::Microsecond) => 1_000,
        DataType::Duration(TimeUnit::Nanosecond) => 1,
        _ => unreachable!(),
    };

    if cast_options.safe {
        let iter = array.iter().map(|v| {
            v?.checked_mul(scale)
                .map(|v| IntervalMonthDayNano::new(0, 0, v))
        });
        Ok(Arc::new(unsafe {
            PrimitiveArray::<IntervalMonthDayNanoType>::from_trusted_len_iter(iter)
        }))
    } else {
        let vec = array
            .iter()
            .map(|v| {
                v.map(|v| {
                    if let Ok(v) = v.mul_checked(scale) {
                        Ok(IntervalMonthDayNano::new(0, 0, v))
                    } else {
                        Err(ArrowError::ComputeError(format!(
                            "Cannot cast to {:?}. Overflowing on {:?}",
                            IntervalMonthDayNanoType::DATA_TYPE,
                            v
                        )))
                    }
                })
                .transpose()
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Arc::new(unsafe {
            PrimitiveArray::<IntervalMonthDayNanoType>::from_trusted_len_iter(vec.iter())
        }))
    }
}

pub(crate) fn make_timestamp_array(
    array: &PrimitiveArray<Int64Type>,
    unit: TimeUnit,
    tz: Option<Arc<str>>,
) -> ArrayRef {
    match unit {
        TimeUnit::Second => Arc::new(
            array
                .reinterpret_cast::<TimestampSecondType>()
                .with_timezone_opt(tz),
        ),
        TimeUnit::Millisecond => Arc::new(
            array
                .reinterpret_cast::<TimestampMillisecondType>()
                .with_timezone_opt(tz),
        ),
        TimeUnit::Microsecond => Arc::new(
            array
                .reinterpret_cast::<TimestampMicrosecondType>()
                .with_timezone_opt(tz),
        ),
        TimeUnit::Nanosecond => Arc::new(
            array
                .reinterpret_cast::<TimestampNanosecondType>()
                .with_timezone_opt(tz),
        ),
    }
}

pub(crate) fn make_duration_array(array: &PrimitiveArray<Int64Type>, unit: TimeUnit) -> ArrayRef {
    match unit {
        TimeUnit::Second => Arc::new(array.reinterpret_cast::<DurationSecondType>()),
        TimeUnit::Millisecond => Arc::new(array.reinterpret_cast::<DurationMillisecondType>()),
        TimeUnit::Microsecond => Arc::new(array.reinterpret_cast::<DurationMicrosecondType>()),
        TimeUnit::Nanosecond => Arc::new(array.reinterpret_cast::<DurationNanosecondType>()),
    }
}

pub(crate) fn cast_timestamp_to_time<T: ArrowTimestampType>(
    array: &dyn Array,
    to_type: &DataType,
    cast_options: &CastOptions,
) -> Result<ArrayRef, ArrowError> {
    let array = array.as_primitive::<T>();
    match to_type {
        DataType::Time32(TimeUnit::Second) => {
            timestamp_to_time::<T, Time32SecondType>(array, cast_options)
        }
        DataType::Time32(TimeUnit::Millisecond) => {
            timestamp_to_time::<T, Time32MillisecondType>(array, cast_options)
        }
        DataType::Time64(TimeUnit::Microsecond) => {
            timestamp_to_time::<T, Time64MicrosecondType>(array, cast_options)
        }
        DataType::Time64(TimeUnit::Nanosecond) => {
            timestamp_to_time::<T, Time64NanosecondType>(array, cast_options)
        }
        _ => Err(ArrowError::InvalidArgumentError(format!(
            "Casting from {} to {to_type} not supported",
            array.data_type()
        ))),
    }
}

trait TimeType: ArrowTemporalType {
    /// Number of units in one second.
    const UNIT_MULTIPLE: i64;

    fn from_naive_time(time: NaiveTime) -> Self::Native;
}

impl TimeType for Time32SecondType {
    const UNIT_MULTIPLE: i64 = 1;

    fn from_naive_time(time: NaiveTime) -> Self::Native {
        time_to_time32s(time)
    }
}

impl TimeType for Time32MillisecondType {
    const UNIT_MULTIPLE: i64 = MILLISECONDS;

    fn from_naive_time(time: NaiveTime) -> Self::Native {
        time_to_time32ms(time)
    }
}

impl TimeType for Time64MicrosecondType {
    const UNIT_MULTIPLE: i64 = MICROSECONDS;

    fn from_naive_time(time: NaiveTime) -> Self::Native {
        time_to_time64us(time)
    }
}

impl TimeType for Time64NanosecondType {
    const UNIT_MULTIPLE: i64 = NANOSECONDS;

    fn from_naive_time(time: NaiveTime) -> Self::Native {
        time_to_time64ns(time)
    }
}

fn timestamp_to_time<T, O>(
    array: &PrimitiveArray<T>,
    cast_options: &CastOptions,
) -> Result<ArrayRef, ArrowError>
where
    T: ArrowTimestampType,
    O: TimeType,
    i64: AsPrimitive<O::Native>,
{
    // A time within one day fits its Time32 or Time64 representation.
    let array = match array.timezone() {
        Some(tz) => {
            let tz: Tz = tz.parse()?;
            let time = |v: i64| {
                as_datetime_with_timezone::<T>(v, tz).map(|d| O::from_naive_time(d.time()))
            };
            if cast_options.safe {
                array.unary_opt::<_, O>(time)
            } else {
                array.try_unary::<_, O, _>(|v| {
                    time(v).ok_or_else(|| {
                        ArrowError::CastError(format!(
                            "Failed to create naive time with {} {}",
                            std::any::type_name::<T>(),
                            v
                        ))
                    })
                })?
            }
        }
        None => array.unary::<_, O>(|v| {
            // The remainder within a day is the time of day; `rem_euclid` keeps it
            // nonnegative for timestamps before the epoch. The units are constants,
            // so the branch and the divisions fold at compile time.
            let from = time_unit_multiple(&T::UNIT);
            let time = v.rem_euclid(SECONDS_IN_DAY * from);
            let time = if from >= O::UNIT_MULTIPLE {
                time / (from / O::UNIT_MULTIPLE)
            } else {
                time * (O::UNIT_MULTIPLE / from)
            };
            time.as_()
        }),
    };
    Ok(Arc::new(array))
}

pub(crate) fn timestamp_to_date32<T: ArrowTimestampType>(
    array: &PrimitiveArray<T>,
    cast_options: &CastOptions,
) -> Result<ArrayRef, ArrowError> {
    let err = |x: i64| {
        ArrowError::CastError(format!(
            "Cannot convert {} {x} to Date32",
            std::any::type_name::<T>()
        ))
    };

    let array: Date32Array = match array.timezone() {
        Some(tz) => {
            let tz: Tz = tz.parse()?;
            let date = |x: i64| {
                as_datetime_with_timezone::<T>(x, tz)
                    .map(|d| Date32Type::from_naive_date(d.date_naive()))
            };
            if cast_options.safe {
                array.unary_opt(date)
            } else {
                array.try_unary(|x| date(x).ok_or_else(|| err(x)))?
            }
        }
        None => {
            // Date32 stores days since the epoch. Round down so that a timestamp
            // just before the epoch belongs to the preceding day.
            let days = |x: i64| x.div_euclid(units_per_day::<T>());
            let all_in_range = match T::UNIT {
                // Every microsecond or nanosecond timestamp lies within the Date32 range.
                TimeUnit::Microsecond | TimeUnit::Nanosecond => true,
                // A branch-free scan lets the common case skip the per-value check.
                _ => {
                    let day = units_per_day::<T>();
                    let (lo, hi) = (i32::MIN as i64 * day, (i32::MAX as i64 + 1) * day);
                    array
                        .values()
                        .iter()
                        .fold(true, |ok, &x| ok & (lo <= x) & (x < hi))
                }
            };
            if all_in_range {
                array.unary(|x| days(x) as i32)
            } else if cast_options.safe {
                array.unary_opt(|x| i32::try_from(days(x)).ok())
            } else {
                array.try_unary(|x| i32::try_from(days(x)).map_err(|_| err(x)))?
            }
        }
    };
    Ok(Arc::new(array))
}

/// Casts a timestamp array to `Date64`.
///
/// `Date64` values must be whole days, so this truncates to the start of the
/// day the same way [`timestamp_to_date32`] does: in the array's timezone when it
/// has one, otherwise rounding down so that a timestamp just before the epoch
/// belongs to the preceding day.
pub(crate) fn timestamp_to_date64<T: ArrowTimestampType>(
    array: &PrimitiveArray<T>,
    cast_options: &CastOptions,
) -> Result<ArrayRef, ArrowError> {
    let err = |x: i64| {
        ArrowError::CastError(format!(
            "Cannot convert {} {x} to Date64",
            std::any::type_name::<T>()
        ))
    };

    let array: Date64Array = match array.timezone() {
        Some(tz) => {
            let tz: Tz = tz.parse()?;
            // Chrono's date range is small enough that the product cannot overflow.
            let date = |x: i64| {
                as_datetime_with_timezone::<T>(x, tz).map(|d| {
                    Date32Type::from_naive_date(d.date_naive()) as i64 * MILLISECONDS_IN_DAY
                })
            };
            if cast_options.safe {
                array.unary_opt(date)
            } else {
                array.try_unary(|x| date(x).ok_or_else(|| err(x)))?
            }
        }
        None => {
            // Rescaling whole days to milliseconds can overflow for second and
            // millisecond timestamps near the ends of the i64 range.
            let date = |x: i64| {
                x.div_euclid(units_per_day::<T>())
                    .checked_mul(MILLISECONDS_IN_DAY)
            };
            if cast_options.safe {
                array.unary_opt(date)
            } else {
                array.try_unary(|x| date(x).ok_or_else(|| err(x)))?
            }
        }
    };
    Ok(Arc::new(array))
}

pub(crate) fn adjust_timestamp_to_timezone<T: ArrowTimestampType>(
    array: PrimitiveArray<Int64Type>,
    to_tz: &Tz,
    cast_options: &CastOptions,
) -> Result<PrimitiveArray<Int64Type>, ArrowError> {
    let adjust = |o| {
        let local = as_datetime::<T>(o)?;
        let offset = resolve_local_offset(to_tz, &local)?.fix();
        T::from_naive_datetime(local - offset, None)
    };
    let adjusted = if cast_options.safe {
        array.unary_opt::<_, Int64Type>(adjust)
    } else {
        array.try_unary::<_, Int64Type, _>(|o| {
            adjust(o).ok_or_else(|| {
                ArrowError::CastError("Cannot cast timezone to different timezone".to_string())
            })
        })?
    };
    Ok(adjusted)
}

/// Units of `unit` in one second.
pub(crate) fn per_second(unit: &TimeUnit) -> i64 {
    match unit {
        TimeUnit::Second => 1,
        TimeUnit::Millisecond => 1_000,
        TimeUnit::Microsecond => 1_000_000,
        TimeUnit::Nanosecond => 1_000_000_000,
    }
}

/// Arrow C++ `GetTimestampConversion`: whether converting `from` to `to`
/// multiplies, and by which factor.
fn unit_conversion(from: &TimeUnit, to: &TimeUnit) -> (bool, i64) {
    let (from, to) = (per_second(from), per_second(to));
    if to >= from {
        (true, to / from)
    } else {
        (false, from / to)
    }
}

/// The unit of a time type.
fn time_unit(data_type: &DataType) -> &TimeUnit {
    match data_type {
        DataType::Time32(unit) | DataType::Time64(unit) => unit,
        _ => unreachable!("only called for time types"),
    }
}

/// `array` with its values read as `data_type`, sharing its buffers.
pub(crate) fn retype(array: &dyn Array, data_type: DataType) -> Result<ArrayRef, ArrowError> {
    Ok(make_array(
        array
            .to_data()
            .into_builder()
            .data_type(data_type)
            .build()?,
    ))
}

/// Converts temporal values between the types of `from` and `to` as Arrow C++
/// does, or returns `None` when the pair is not a temporal conversion: units
/// and dates shift with Arrow C++ `ShiftTime`, and timestamps convert to dates
/// and times of day in their time zone.
///
/// # Errors
///
/// Returns [`ArrowError::CastError`] for an unknown time zone, a value that
/// overflows without `allow_time_overflow`, or one that loses precision
/// without `allow_time_truncate`.
pub(crate) fn conversion_temporal(
    array: &dyn Array,
    to_type: &DataType,
    conversion: &ConversionOptions,
) -> Option<Result<ArrayRef, ArrowError>> {
    use DataType::*;
    const MILLIS_PER_DAY: i64 = 86_400_000;
    let shift = |multiply, factor| {
        Some(match (array.data_type(), to_type) {
            (Date32 | Time32(_), Date64 | Time64(_) | Timestamp(..)) => {
                shift_time::<Int32Type, Int64Type>(array, to_type, multiply, factor, conversion)
            }
            (Date64 | Time64(_) | Timestamp(..), Date32 | Time32(_)) => {
                shift_time::<Int64Type, Int32Type>(array, to_type, multiply, factor, conversion)
            }
            (Date32 | Time32(_), _) => {
                shift_time::<Int32Type, Int32Type>(array, to_type, multiply, factor, conversion)
            }
            _ => shift_time::<Int64Type, Int64Type>(array, to_type, multiply, factor, conversion),
        })
    };
    match (array.data_type(), to_type) {
        (Timestamp(from, _), Timestamp(to, _)) | (Duration(from), Duration(to)) => {
            if from == to {
                Some(retype(array, to_type.clone()))
            } else {
                let (multiply, factor) = unit_conversion(from, to);
                shift(multiply, factor)
            }
        }
        (Time32(_) | Time64(_), Time32(_) | Time64(_)) => {
            let (multiply, factor) =
                unit_conversion(time_unit(array.data_type()), time_unit(to_type));
            shift(multiply, factor)
        }
        (Date32, Date64) => shift(true, MILLIS_PER_DAY),
        (Date64, Date32) => shift(false, MILLIS_PER_DAY),
        (Date32, Timestamp(to, _)) => shift(true, per_second(to) * 86_400),
        (Date64, Timestamp(to, _)) => {
            let (multiply, factor) = unit_conversion(&TimeUnit::Millisecond, to);
            shift(multiply, factor)
        }
        (Timestamp(unit, tz), Date32 | Date64 | Time32(_) | Time64(_)) => Some(
            localized_timestamp(array, unit, tz.as_deref(), to_type, conversion),
        ),
        _ => None,
    }
}

/// Arrow C++ `ShiftTime`: multiplies or divides every value by `factor`,
/// refusing a product outside the `i64` range unless `allow_time_overflow`
/// and a quotient with a remainder unless `allow_time_truncate`. The result
/// keeps the low bits of the value.
fn shift_time<I, O>(
    array: &dyn Array,
    to_type: &DataType,
    multiply: bool,
    factor: i64,
    conversion: &ConversionOptions,
) -> Result<ArrayRef, ArrowError>
where
    I: ArrowPrimitiveType,
    O: ArrowPrimitiveType,
    I::Native: AsPrimitive<i64>,
    i64: AsPrimitive<O::Native>,
    O::Native: AsPrimitive<i64>,
{
    let values = retype(array, I::DATA_TYPE)?;
    let values = values.as_primitive::<I>();
    let from_type = array.data_type();
    let shifted: PrimitiveArray<O> = if factor == 1 {
        values.unary(|v| v.as_().as_())
    } else if multiply {
        if conversion.allow_time_overflow {
            values.unary(|v| v.as_().wrapping_mul(factor).as_())
        } else {
            let (min, max) = (i64::MIN / factor, i64::MAX / factor);
            values.try_unary(|v| {
                let v: i64 = v.as_();
                if v < min || v > max {
                    return Err(ArrowError::CastError(format!(
                        "Casting from {from_type} to {to_type} would result in out of bounds timestamp: {v}"
                    )));
                }
                Ok((v * factor).as_())
            })?
        }
    } else if conversion.allow_time_truncate {
        values.unary(|v| (v.as_() / factor).as_())
    } else {
        values.try_unary(|v| {
            let v: i64 = v.as_();
            let shifted: O::Native = (v / factor).as_();
            if shifted.as_().wrapping_mul(factor) != v {
                return Err(ArrowError::CastError(format!(
                    "Casting from {from_type} to {to_type} would lose data: {v}"
                )));
            }
            Ok(shifted)
        })?
    };
    retype(&shifted, to_type.clone())
}

/// Arrow C++ timestamp to date and time of day conversion: each instant is
/// moved to the local time of `tz`, then floored to its day, or reduced to the
/// time since its local midnight in the target unit.
///
/// # Errors
///
/// Returns [`ArrowError::CastError`] for a zone that is not a time zone, an
/// instant whose offset chrono cannot find, or a local day outside the 32-bit
/// days Arrow C++ counts, and for a time of day that loses data.
fn localized_timestamp(
    array: &dyn Array,
    unit: &TimeUnit,
    tz: Option<&str>,
    to_type: &DataType,
    conversion: &ConversionOptions,
) -> Result<ArrayRef, ArrowError> {
    let tz = zone(tz)?;
    let per_second = per_second(unit);
    let per_day = per_second * 86_400;
    // The local day and time of day of an instant.
    let local = move |v: i64| -> Result<(i32, i64), ArrowError> {
        let local = match &tz {
            None => v,
            Some(tz) => {
                let offset = utc_offset(tz, v, per_second).ok_or_else(|| {
                    ArrowError::CastError(format!(
                        "Timestamp {v} is outside the range of the time zone database"
                    ))
                })?;
                v.wrapping_add(offset as i64 * per_second)
            }
        };
        let day = i32::try_from(local.div_euclid(per_day)).map_err(|_| {
            ArrowError::CastError(format!("Timestamp {v} has a local day outside 32 bits"))
        })?;
        Ok((day, local.rem_euclid(per_day)))
    };
    let values = retype(array, DataType::Int64)?;
    let values = values.as_primitive::<Int64Type>();
    let result: ArrayRef = match to_type {
        DataType::Date32 => {
            Arc::new(values.try_unary::<_, Int32Type, ArrowError>(|v| Ok(local(v)?.0))?)
        }
        DataType::Date64 => Arc::new(
            values
                .try_unary::<_, Int64Type, ArrowError>(|v| Ok(local(v)?.0 as i64 * 86_400_000))?,
        ),
        DataType::Time32(to) | DataType::Time64(to) => {
            let (multiply, factor) = unit_conversion(unit, to);
            let wide = matches!(to_type, DataType::Time64(_));
            let scaled: PrimitiveArray<Int64Type> = if multiply {
                values.try_unary(|v| Ok::<_, ArrowError>(local(v)?.1.wrapping_mul(factor)))?
            } else if conversion.allow_time_truncate {
                values.try_unary(|v| Ok::<_, ArrowError>(local(v)?.1 / factor))?
            } else {
                values.try_unary(|v| {
                    let time = local(v)?.1;
                    if time % factor != 0 {
                        return Err(ArrowError::CastError(format!(
                            "Cast would lose data: {time}"
                        )));
                    }
                    Ok(time / factor)
                })?
            };
            if wide {
                Arc::new(scaled)
            } else {
                Arc::new(scaled.unary::<_, Int32Type>(|v| v as i32))
            }
        }
        _ => unreachable!("only called for date and time targets"),
    };
    retype(&result, to_type.clone())
}

/// The time zone named by a timestamp type, as Arrow C++ `LocateZone` finds it.
///
/// # Errors
///
/// Returns [`ArrowError::CastError`] for a name that is not a time zone.
pub(crate) fn zone(tz: Option<&str>) -> Result<Option<Tz>, ArrowError> {
    // Arrow C++ reads an empty time zone as none.
    tz.filter(|tz| !tz.is_empty())
        .map(|tz| {
            let refused = |error: String| {
                ArrowError::CastError(format!("Cannot locate or parse timezone '{tz}': {error}"))
            };
            match tz.strip_prefix(['+', '-']) {
                Some(offset) => {
                    let (hours, minutes) = cpp_offset(tz.len(), offset)
                        .ok_or_else(|| refused("not an offset".into()))?;
                    format!("{}{hours:02}:{minutes:02}", &tz[..1]).parse::<Tz>()
                }
                None => tz.parse::<Tz>(),
            }
            .map_err(|error| refused(error.to_string()))
        })
        .transpose()
}

/// The hours and minutes of the offset of the zone `+offset` or `-offset`,
/// `len` characters long, as Arrow C++ `LocateZone` reads them: `HH:MM` in
/// six characters, else the first four characters as `HHMM` in five or six,
/// with fewer than 24 hours and 60 minutes.
fn cpp_offset(len: usize, offset: &str) -> Option<(u8, u8)> {
    let number = |range: std::ops::Range<usize>| {
        let digits = offset.get(range)?;
        digits
            .bytes()
            .all(|b| b.is_ascii_digit())
            .then(|| digits.parse::<u8>().ok())?
    };
    let colon = len == 6 && offset.as_bytes().get(2) == Some(&b':');
    let parsed = match (colon, number(0..2), number(3..5)) {
        (true, Some(hours), Some(minutes)) if hours < 24 && minutes < 60 => Some((hours, minutes)),
        _ => None,
    };
    parsed.or_else(|| match (len, number(0..2), number(2..4)) {
        (5 | 6, Some(hours), Some(minutes)) if hours < 24 && minutes < 60 => Some((hours, minutes)),
        _ => None,
    })
}

/// The offset from UTC in seconds of `tz` at the instant `value`, counted in
/// units of which `per_second` make a second, or `None` outside the years
/// chrono represents.
pub(crate) fn utc_offset(tz: &Tz, value: i64, per_second: i64) -> Option<i32> {
    DateTime::from_timestamp(value.div_euclid(per_second), 0).map(|utc| {
        tz.offset_from_utc_datetime(&utc.naive_utc())
            .fix()
            .local_minus_utc()
    })
}
