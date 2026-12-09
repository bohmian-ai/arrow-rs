// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::cast::*;

pub(crate) fn cast_struct_to_struct(
    array: &StructArray,
    from_fields: Fields,
    to_fields: Fields,
    cast_options: &CastContext,
) -> Result<ArrayRef, ArrowError> {
    if cast_options.conversion.is_some() {
        return conversion_struct_to_struct(array, &to_fields, cast_options);
    }
    // Fast path: if field names are in the same order, we can just zip and cast
    let fields_match_order = from_fields.len() == to_fields.len()
        && from_fields
            .iter()
            .zip(to_fields.iter())
            .all(|(f1, f2)| f1.name() == f2.name());

    let fields = if fields_match_order {
        // Fast path: cast columns in order if their names match
        cast_struct_fields_in_order(array, to_fields.clone(), cast_options)?
    } else {
        let all_fields_match_by_name = to_fields.iter().all(|to_field| {
            from_fields
                .iter()
                .any(|from_field| from_field.name() == to_field.name())
        });

        if all_fields_match_by_name {
            // Slow path: match fields by name and reorder
            cast_struct_fields_by_name(array, from_fields.clone(), to_fields.clone(), cast_options)?
        } else {
            // Fallback: cast field by field in order
            cast_struct_fields_in_order(array, to_fields.clone(), cast_options)?
        }
    };

    let array = StructArray::try_new(to_fields.clone(), fields, array.nulls().cloned())?;
    Ok(Arc::new(array) as ArrayRef)
}

/// Casts `array` as Arrow C++ `CastStruct` does: each target field takes the
/// first source field of its name that no earlier target field took, and a
/// nullable target field without one is all null. The struct's validity is
/// kept.
///
/// # Errors
///
/// [`ArrowError::SchemaError`], the Arrow C++ type error, for a non-nullable
/// target field without a source field; [`ArrowError::CastError`] for a
/// nullable source field holding nulls cast to a non-nullable one; and any
/// error of casting a field.
fn conversion_struct_to_struct(
    array: &StructArray,
    to_fields: &Fields,
    cast_options: &CastContext,
) -> Result<ArrayRef, ArrowError> {
    let from_fields = array.fields();
    let mut taken = vec![false; from_fields.len()];
    let mut sources = Vec::with_capacity(to_fields.len());
    for to_field in to_fields {
        let source = (0..from_fields.len())
            .find(|&index| !taken[index] && from_fields[index].name() == to_field.name());
        match source {
            Some(index) => taken[index] = true,
            None if to_field.is_nullable() => {}
            None => {
                return Err(ArrowError::SchemaError(format!(
                    "struct fields don't match: non-nullable out field `{}` not found in in fields {}",
                    to_field.name(),
                    array.data_type()
                )));
            }
        }
        sources.push(source);
    }
    let columns = sources
        .into_iter()
        .zip(to_fields)
        .map(|(source, to_field)| {
            let Some(index) = source else {
                return Ok(new_null_array(to_field.data_type(), array.len()));
            };
            let from_field = &from_fields[index];
            let values = array.column(index);
            // Arrow C++ counts every value of a null array as null.
            let nulls = if values.data_type() == &DataType::Null {
                values.len()
            } else {
                values.null_count()
            };
            if from_field.is_nullable() && !to_field.is_nullable() && nulls > 0 {
                return Err(ArrowError::CastError(format!(
                    "field '{}' of type {} has nulls. Can't cast to non-nullable field '{}' of type {}",
                    from_field.name(),
                    from_field.data_type(),
                    to_field.name(),
                    to_field.data_type()
                )));
            }
            cast_field_with_context(values, from_field, to_field, cast_options)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let array = StructArray::try_new_with_length(
        to_fields.clone(),
        columns,
        array.nulls().cloned(),
        array.len(),
    )?;
    Ok(Arc::new(array))
}

fn cast_struct_fields_by_name(
    array: &StructArray,
    from_fields: Fields,
    to_fields: Fields,
    cast_options: &CastContext,
) -> Result<Vec<ArrayRef>, ArrowError> {
    to_fields
        .iter()
        .map(|to_field| {
            let from_field_idx = from_fields
                .iter()
                .position(|from_field| from_field.name() == to_field.name())
                .unwrap(); // safe because we checked above
            let column = array.column(from_field_idx);
            cast_with_context(column, to_field.data_type(), cast_options)
        })
        .collect::<Result<Vec<ArrayRef>, ArrowError>>()
}

fn cast_struct_fields_in_order(
    array: &StructArray,
    to_fields: Fields,
    cast_options: &CastContext,
) -> Result<Vec<ArrayRef>, ArrowError> {
    array
        .columns()
        .iter()
        .zip(to_fields.iter())
        .map(|(l, field)| cast_with_context(l, field.data_type(), cast_options))
        .collect::<Result<Vec<ArrayRef>, ArrowError>>()
}
