// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! [`VariantArrayBuilder`] implementation

use crate::VariantArray;
use arrow::array::builder::make_view;
use arrow::array::{ArrayRef, BinaryArray, BinaryViewArray, NullBufferBuilder, StructArray};
use arrow::buffer::{Buffer, OffsetBuffer};
use arrow_schema::{ArrowError, DataType, Field, Fields};
use parquet_variant::{
    BuilderSpecificState, ListBuilder, MetadataBuilder, ObjectBuilder, Variant, VariantBuilderExt,
    VariantMetadata,
};
use parquet_variant::{
    ParentState, ReadOnlyMetadataBuilder, ValueBuilder, WritableMetadataBuilder,
};
use std::sync::Arc;

/// A builder for [`VariantArray`]
///
/// This builder is used to construct a `VariantArray` and allows APIs for
/// adding metadata
///
/// [`Self::build`] creates a `VariantArray` using [`BinaryViewArray`] for both the metadata and
/// value fields; [`Self::build_binary`] uses [`BinaryArray`] instead.
///
/// `VariantArrayBuilder` implements [`VariantBuilderExt`], so you append values
/// and nested objects or lists the same way as when building a single
/// [`Variant`] value with [`VariantBuilder`], rather than constructing a
/// `VariantBuilder` per row.
///
/// [`VariantBuilder`]: parquet_variant::VariantBuilder
/// [`VariantBuilderExt`]: parquet_variant::VariantBuilderExt
///
/// # TODO
/// 1. Support shredding: <https://github.com/apache/arrow-rs/issues/7895>
///
/// ## Example:
/// ```
/// # use arrow::array::Array;
/// # use parquet_variant::{Variant, VariantBuilder, VariantBuilderExt};
/// # use parquet_variant_compute::VariantArrayBuilder;
/// # use parquet_variant::ShortString;
/// // Create a new VariantArrayBuilder with a capacity of 100 rows
/// let mut builder = VariantArrayBuilder::new(100);
/// // append variant values
/// builder.append_variant(Variant::from(42));
/// // append a null row (note not a Variant::Null)
/// builder.append_null();
/// // append an object to the builder using VariantBuilderExt methods directly
/// builder.new_object()
///   .with_field("foo", "bar")
///   .finish();
///
/// // bulk insert a list of values
/// // `Option::None` is a null value
/// builder.extend([None, Some(Variant::from("norm"))]);
///
/// // create the final VariantArray
/// let variant_array = builder.build();
/// assert_eq!(variant_array.len(), 5);
/// // // Access the values
/// // row 1 is not null and is an integer
/// assert!(!variant_array.is_null(0));
/// assert_eq!(variant_array.value(0), Variant::from(42i32));
/// // row 1 is null
/// assert!(variant_array.is_null(1));
/// // row 2 is not null and is an object
/// assert!(!variant_array.is_null(2));
/// let value = variant_array.value(2);
/// let obj = value.as_object().expect("expected object");
/// assert_eq!(obj.get("foo"), Some(Variant::from("bar")));
/// // row 3 is null
/// assert!(variant_array.is_null(3));
/// // row 4 is not null and is a short string
/// assert!(!variant_array.is_null(4));
/// let value = variant_array.value(4);
/// assert_eq!(value, Variant::ShortString(ShortString::try_new("norm").unwrap()));
/// ```
#[derive(Debug)]
pub struct VariantArrayBuilder {
    /// Nulls
    nulls: NullBufferBuilder,
    /// builder for all the metadata
    metadata_builder: WritableMetadataBuilder,
    /// ending offset for each serialized metadata dictionary in the buffer
    metadata_offsets: Vec<usize>,
    /// builder for values
    value_builder: ValueBuilder,
    /// ending offset for each serialized variant value in the buffer
    value_offsets: Vec<usize>,
    /// The fields of the final `StructArray`
    ///
    /// TODO: 1) Add extension type metadata
    /// TODO: 2) Add support for shredding
    fields: Fields,
}

impl VariantArrayBuilder {
    pub fn new(row_capacity: usize) -> Self {
        // The subfields are expected to be non-nullable according to the parquet variant spec.
        let metadata_field = Field::new("metadata", DataType::BinaryView, false);
        let value_field = Field::new("value", DataType::BinaryView, false);

        Self {
            nulls: NullBufferBuilder::new(row_capacity),
            metadata_builder: WritableMetadataBuilder::default(),
            metadata_offsets: Vec::with_capacity(row_capacity),
            value_builder: ValueBuilder::new(),
            value_offsets: Vec::with_capacity(row_capacity),
            fields: Fields::from(vec![metadata_field, value_field]),
        }
    }

    /// Build the final builder
    pub fn build(self) -> VariantArray {
        let Self {
            mut nulls,
            metadata_builder,
            metadata_offsets,
            value_builder,
            value_offsets,
            fields,
        } = self;

        let metadata_buffer = metadata_builder.into_inner();
        let metadata_array = binary_view_array_from_buffers(metadata_buffer, metadata_offsets);

        let value_buffer = value_builder.into_inner();
        let value_array = binary_view_array_from_buffers(value_buffer, value_offsets);

        // The build the final struct array
        let inner = StructArray::new(
            fields,
            vec![
                Arc::new(metadata_array) as ArrayRef,
                Arc::new(value_array) as ArrayRef,
            ],
            nulls.finish(),
        );
        // TODO add arrow extension type metadata

        VariantArray::try_new(&inner).expect("valid VariantArray by construction")
    }

    /// Build the final array with [`BinaryArray`] `metadata` and `value` children.
    ///
    /// The children take ownership of the builder's byte buffers without copying them and the
    /// row boundaries become their `i32` offsets, so each row holds exactly the bytes and
    /// validity that [`Self::build`] gives it.
    ///
    /// # Errors
    ///
    /// Returns [`ArrowError::OffsetOverflowError`] when either buffer exceeds `i32::MAX` bytes.
    pub fn build_binary(self) -> Result<VariantArray, ArrowError> {
        let Self {
            mut nulls,
            metadata_builder,
            metadata_offsets,
            value_builder,
            value_offsets,
            fields: _,
        } = self;

        let metadata = binary_array_from_buffers(metadata_builder.into_inner(), metadata_offsets)?;
        let value = binary_array_from_buffers(value_builder.into_inner(), value_offsets)?;
        let fields = Fields::from(vec![
            Field::new("metadata", DataType::Binary, false),
            Field::new("value", DataType::Binary, false),
        ]);
        let inner = StructArray::try_new(
            fields,
            vec![Arc::new(metadata) as ArrayRef, Arc::new(value) as ArrayRef],
            nulls.finish(),
        )?;
        VariantArray::try_new(&inner)
    }

    /// Captures the builder state after its last completed row, for [`Self::rollback`].
    pub fn checkpoint(&self) -> VariantArrayCheckpoint {
        VariantArrayCheckpoint {
            rows: self.value_offsets.len(),
            metadata_bytes: self.metadata_builder.offset(),
            value_bytes: self.value_builder.offset(),
            has_nulls: self.nulls.as_slice().is_some(),
        }
    }

    /// Restores the builder to `checkpoint`, discarding every row appended since: the row
    /// boundaries, the metadata and value bytes, and the validity, including whether any null
    /// has been recorded. Byte and offset buffer capacity is retained.
    ///
    /// # Panics
    ///
    /// If `checkpoint` is ahead of this builder, which happens only when it was taken from
    /// another builder or this builder was already rolled back to an earlier checkpoint.
    pub fn rollback(&mut self, checkpoint: VariantArrayCheckpoint) {
        let current = self.checkpoint();
        assert!(
            checkpoint.rows <= current.rows
                && checkpoint.metadata_bytes <= current.metadata_bytes
                && checkpoint.value_bytes <= current.value_bytes
                && (current.has_nulls || !checkpoint.has_nulls),
            "checkpoint {checkpoint:?} is ahead of this builder {current:?}"
        );
        self.metadata_builder.truncate(checkpoint.metadata_bytes);
        self.metadata_offsets.truncate(checkpoint.rows);
        self.value_builder.truncate(checkpoint.value_bytes);
        self.value_offsets.truncate(checkpoint.rows);
        if checkpoint.has_nulls == current.has_nulls {
            self.nulls.truncate(checkpoint.rows);
        } else {
            // Only the rolled-back rows were null, so drop the bitmap they materialized: the
            // built array then carries no validity buffer, as it would have at the checkpoint.
            self.nulls = NullBufferBuilder::new_with_len(checkpoint.rows);
        }
    }

    /// The `metadata` and `value` bytes of the last row, or `None` when the builder is empty or
    /// its last row is null.
    pub fn last_value_bytes(&self) -> Option<(&[u8], &[u8])> {
        let row = self.value_offsets.len().checked_sub(1)?;
        if !self.nulls.is_valid(row) {
            return None;
        }
        let start = |offsets: &[usize]| row.checked_sub(1).map_or(0, |prev| offsets[prev]);
        let metadata = &self.metadata_builder.as_bytes()
            [start(&self.metadata_offsets)..self.metadata_offsets[row]];
        let value =
            &self.value_builder.as_bytes()[start(&self.value_offsets)..self.value_offsets[row]];
        Some((metadata, value))
    }

    /// Appends a null row to the builder.
    pub fn append_null(&mut self) {
        self.nulls.append_null();
        // The subfields are expected to be non-nullable according to the parquet variant spec.
        self.metadata_offsets.push(self.metadata_builder.offset());
        self.value_offsets.push(self.value_builder.offset());
    }

    /// Appends `n` null rows to the builder.
    pub fn append_nulls(&mut self, n: usize) {
        self.nulls.append_n_nulls(n);
        // The subfields are expected to be non-nullable according to the parquet variant spec.
        let metadata_offset = self.metadata_builder.offset();
        let value_offset = self.value_builder.offset();
        self.metadata_offsets
            .extend(std::iter::repeat_n(metadata_offset, n));
        self.value_offsets
            .extend(std::iter::repeat_n(value_offset, n));
    }

    /// Append the [`Variant`] to the builder as the next row
    pub fn append_variant(&mut self, variant: Variant) {
        ValueBuilder::append_variant(self.parent_state(), variant);
    }

    /// Creates a builder-specific parent state
    fn parent_state(&mut self) -> ParentState<'_, ArrayBuilderState<'_>> {
        let state = ArrayBuilderState {
            metadata_offsets: &mut self.metadata_offsets,
            value_offsets: &mut self.value_offsets,
            nulls: &mut self.nulls,
        };

        ParentState::new(&mut self.value_builder, &mut self.metadata_builder, state)
    }
}

/// A [`VariantArrayBuilder`] state at a completed-row boundary; see
/// [`VariantArrayBuilder::checkpoint`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VariantArrayCheckpoint {
    rows: usize,
    metadata_bytes: usize,
    value_bytes: usize,
    has_nulls: bool,
}

impl<'m, 'v> Extend<Option<Variant<'m, 'v>>> for VariantArrayBuilder {
    fn extend<T: IntoIterator<Item = Option<Variant<'m, 'v>>>>(&mut self, iter: T) {
        for v in iter {
            match v {
                Some(v) => self.append_variant(v),
                None => self.append_null(),
            }
        }
    }
}

/// Builder-specific state for array building that manages array-level offsets and nulls. See
/// [`VariantBuilderExt`] for details.
#[derive(Debug)]
pub struct ArrayBuilderState<'a> {
    metadata_offsets: &'a mut Vec<usize>,
    value_offsets: &'a mut Vec<usize>,
    nulls: &'a mut NullBufferBuilder,
}

// All changes are pending until finalized
impl BuilderSpecificState for ArrayBuilderState<'_> {
    fn finish(
        &mut self,
        metadata_builder: &mut dyn MetadataBuilder,
        value_builder: &mut ValueBuilder,
    ) {
        self.metadata_offsets.push(metadata_builder.finish());
        self.value_offsets.push(value_builder.offset());
        self.nulls.append_non_null();
    }
}

impl VariantBuilderExt for VariantArrayBuilder {
    type State<'a>
        = ArrayBuilderState<'a>
    where
        Self: 'a;

    /// Appending NULL to a variant array produces an actual NULL value
    fn append_null(&mut self) {
        self.append_null();
    }

    fn append_value<'m, 'v>(&mut self, value: impl Into<Variant<'m, 'v>>) {
        self.append_variant(value.into());
    }

    fn try_new_list(&mut self) -> Result<ListBuilder<'_, Self::State<'_>>, ArrowError> {
        Ok(ListBuilder::new(self.parent_state(), false))
    }

    fn try_new_object(&mut self) -> Result<ObjectBuilder<'_, Self::State<'_>>, ArrowError> {
        Ok(ObjectBuilder::new(self.parent_state(), false))
    }
}

/// A builder for creating only the value column of a [`VariantArray`]
///
/// This builder is used when you have existing metadata and only need to build
/// the value column. It's useful for scenarios like variant unshredding, data
/// transformation, or filtering where you want to reuse existing metadata.
///
/// The builder produces a [`BinaryViewArray`] that can be combined with existing
/// metadata to create a complete [`VariantArray`].
///
/// # Example:
/// ```
/// # use arrow::array::Array;
/// # use parquet_variant::{Variant};
/// # use parquet_variant_compute::VariantValueArrayBuilder;
/// // Create a variant value builder for 10 rows
/// let mut builder = VariantValueArrayBuilder::new(10);
///
/// // Append some values with their corresponding metadata, which the
/// // builder takes advantage of to avoid creating new metadata.
/// builder.append_value(Variant::from(42));
/// builder.append_null();
/// builder.append_value(Variant::from("hello"));
///
/// // Build the final value array
/// let value_array = builder.build().unwrap();
/// assert_eq!(value_array.len(), 3);
/// ```
#[derive(Debug)]
pub struct VariantValueArrayBuilder {
    value_builder: ValueBuilder,
    value_offsets: Vec<usize>,
    nulls: NullBufferBuilder,
    /// Input buffers that rows appended by [`Self::append_shared`] reference.
    shared_buffers: Vec<Buffer>,
    /// Each referencing row, its index in `shared_buffers`, and its byte range there.
    shared_rows: Vec<SharedRow>,
}

/// A row whose value bytes stay in an input buffer; see
/// [`VariantValueArrayBuilder::append_shared`].
#[derive(Debug)]
struct SharedRow {
    row: usize,
    buffer: usize,
    offset: usize,
    len: usize,
}

impl VariantValueArrayBuilder {
    /// Create a new `VariantValueArrayBuilder` with the specified row capacity
    pub fn new(row_capacity: usize) -> Self {
        Self::with_capacity(row_capacity, 0)
    }

    /// Create a new `VariantValueArrayBuilder` that can hold `row_capacity` rows and
    /// `byte_capacity` value bytes without reallocating.
    pub fn with_capacity(row_capacity: usize, byte_capacity: usize) -> Self {
        Self {
            value_builder: ValueBuilder::with_capacity(byte_capacity),
            value_offsets: Vec::with_capacity(row_capacity),
            nulls: NullBufferBuilder::new(row_capacity),
            shared_buffers: Vec::new(),
            shared_rows: Vec::new(),
        }
    }

    /// Like [`Self::with_capacity`], but returns an error instead of aborting when the value
    /// bytes or row offsets cannot be allocated.
    ///
    /// Use this when `byte_capacity` comes from the size of an input the caller has already
    /// admitted, so an oversized request surfaces as an error rather than an abort.
    pub fn try_with_capacity(
        row_capacity: usize,
        byte_capacity: usize,
    ) -> Result<Self, ArrowError> {
        let mut value_offsets = Vec::new();
        value_offsets.try_reserve_exact(row_capacity).map_err(|e| {
            ArrowError::MemoryError(format!(
                "cannot reserve {row_capacity} variant offsets: {e}"
            ))
        })?;
        Ok(Self {
            value_builder: ValueBuilder::try_with_capacity(byte_capacity)?,
            value_offsets,
            nulls: NullBufferBuilder::new(row_capacity),
            shared_buffers: Vec::new(),
            shared_rows: Vec::new(),
        })
    }

    /// Appends a row whose complete value is `buffer[offset..offset + len]` of an input array,
    /// referencing those bytes instead of copying them.
    ///
    /// The bytes must be a whole Variant value encoded against the metadata this row is built
    /// with, and `offset + len` must fit a view's `u32` offset. [`Self::build`] keeps the
    /// reference only when the referenced bytes are at least half of the buffer's allocation,
    /// so a few rows never keep a mostly unused input buffer alive; otherwise it copies them.
    pub(crate) fn append_shared(&mut self, buffer: &Buffer, offset: usize, len: usize) {
        let index = match self
            .shared_buffers
            .iter()
            .position(|shared| shared.ptr_eq(buffer))
        {
            Some(index) => index,
            None => {
                self.shared_buffers.push(buffer.clone());
                self.shared_buffers.len() - 1
            }
        };
        self.shared_rows.push(SharedRow {
            row: self.value_offsets.len(),
            buffer: index,
            offset,
            len,
        });
        self.value_offsets.push(self.value_builder.offset());
        self.nulls.append_non_null();
    }

    /// Makes room for a row of at most `row` value bytes, part of an input of `total` bytes of
    /// which `consumed` bytes came before it.
    ///
    /// When the buffer cannot hold the row, it reserves the rest of the input at the share of
    /// the input written so far plus an eighth, at least the row and at most the rest of the
    /// input, so a buffer built from uniform rows is allocated about once instead of growing by
    /// doubling, while a mostly typed input reserves little. [`Self::build`] still drops any
    /// unused capacity.
    pub(crate) fn reserve_for_row(&mut self, row: usize, consumed: usize, total: usize) {
        let written = self.value_builder.offset();
        if self.value_builder.capacity() - written >= row {
            return;
        }
        let rest = total.saturating_sub(consumed).max(row);
        let projected = match consumed {
            0 => row,
            consumed => (written as u128 * rest as u128 / consumed as u128) as usize,
        };
        let margin = projected / 8;
        self.value_builder
            .reserve_exact(projected.saturating_add(margin).clamp(row, rest));
    }

    /// Build the final value array
    ///
    /// Returns a [`BinaryViewArray`] containing the serialized variant values.
    /// This can be combined with existing metadata to create a complete [`VariantArray`].
    pub fn build(self) -> Result<BinaryViewArray, ArrowError> {
        let Self {
            value_builder,
            value_offsets,
            mut nulls,
            shared_buffers,
            shared_rows,
        } = self;
        let mut value_buffer = value_builder.into_inner();
        // A buffer stays referenced only when its rows use at least half of its allocation; the
        // rows of every other buffer are copied after the built rows.
        let mut used = vec![0_usize; shared_buffers.len()];
        for shared in &shared_rows {
            used[shared.buffer] += shared.len;
        }
        let mut buffers = Vec::with_capacity(shared_buffers.len() + 1);
        let mut index = Vec::with_capacity(shared_buffers.len());
        let mut copied = 0;
        for (buffer, used) in shared_buffers.iter().zip(used) {
            if used.saturating_mul(2) >= buffer.capacity().max(buffer.len()) {
                buffers.push(buffer.clone());
                index.push(Some(buffers.len() as u32));
            } else {
                copied += used;
                index.push(None);
            }
        }
        value_buffer.reserve_exact(copied);
        let mut patches = Vec::with_capacity(shared_rows.len());
        for shared in &shared_rows {
            let end = shared.offset + shared.len;
            let patch = match index[shared.buffer] {
                Some(buffer) => (buffer, shared.offset),
                None => {
                    let start = value_buffer.len();
                    value_buffer
                        .extend_from_slice(&shared_buffers[shared.buffer][shared.offset..end]);
                    (0, start)
                }
            };
            patches.push(patch);
        }
        drop(shared_buffers);
        // The array keeps the whole allocation alive, so drop any unused capacity.
        value_buffer.shrink_to_fit();
        let array = binary_view_array_from_buffers(value_buffer, value_offsets);
        let nulls = nulls.finish();
        if shared_rows.is_empty() && nulls.is_none() {
            return Ok(array);
        }
        let (views, own, _) = array.into_parts();
        let mut views = views.to_vec();
        buffers.insert(0, own[0].clone());
        for (shared, (buffer, offset)) in shared_rows.iter().zip(patches) {
            let bytes = &buffers[buffer as usize][offset..offset + shared.len];
            views[shared.row] = make_view(bytes, buffer, offset as u32);
        }
        BinaryViewArray::try_new(views.into(), buffers, nulls)
    }

    /// Append a null row to the builder
    ///
    /// WARNING: It is only valid to call this method when building the `value` field of a shredded
    /// variant column (which is nullable). The `value` field of a binary (unshredded) variant
    /// column is non-nullable, and callers should instead invoke [`Self::append_value`] with
    /// `Variant::Null`, passing the appropriate metadata value.
    pub fn append_null(&mut self) {
        self.value_offsets.push(self.value_builder.offset());
        self.nulls.append_null();
    }

    /// Append a variant value with its corresponding metadata
    ///
    /// # Arguments
    /// * `value` - The variant value to append
    /// * `metadata` - The metadata dictionary for this variant (used for field name resolution)
    ///
    /// # Returns
    /// * `Ok(())` if the value was successfully appended
    /// * `Err(ArrowError)` if the variant contains field names not found in the metadata
    ///
    /// # Example
    /// ```
    /// # use parquet_variant::Variant;
    /// # use parquet_variant_compute::VariantValueArrayBuilder;
    /// let mut builder = VariantValueArrayBuilder::new(10);
    /// builder.append_value(Variant::from(42));
    /// ```
    pub fn append_value(&mut self, value: Variant<'_, '_>) {
        // NOTE: Have to clone because the builder consumes `value`
        self.builder_ext(&value.metadata().clone())
            .append_value(value);
    }

    /// Creates a builder-specific parent state.
    ///
    /// For example, this can be useful for code that wants to copy a subset of fields from an
    /// object `value` as a new row of `value_array_builder`:
    ///
    /// ```no_run
    /// # use parquet_variant::{ObjectBuilder, ReadOnlyMetadataBuilder, Variant};
    /// # use parquet_variant_compute::VariantValueArrayBuilder;
    /// # let value = Variant::Null;
    /// # let mut value_array_builder = VariantValueArrayBuilder::new(0);
    /// # fn should_keep(field_name: &str) -> bool { todo!() };
    /// let Variant::Object(obj) = value else {
    ///     panic!("Not a variant object");
    /// };
    /// let mut metadata_builder = ReadOnlyMetadataBuilder::new(&obj.metadata);
    /// let state = value_array_builder.parent_state(&mut metadata_builder);
    /// let mut object_builder = ObjectBuilder::new(state, false);
    /// for (field_name, field_value) in obj.iter() {
    ///     if should_keep(field_name) {
    ///         object_builder.insert_bytes(field_name, field_value);
    ///     }
    /// }
    ///  object_builder.finish(); // appends the filtered object
    /// ```
    pub fn parent_state<'a>(
        &'a mut self,
        metadata_builder: &'a mut dyn MetadataBuilder,
    ) -> ParentState<'a, ValueArrayBuilderState<'a>> {
        let state = ValueArrayBuilderState {
            value_offsets: &mut self.value_offsets,
            nulls: &mut self.nulls,
        };

        ParentState::new(&mut self.value_builder, metadata_builder, state)
    }

    /// Creates a thin [`VariantBuilderExt`] wrapper for this builder, which hides the `metadata`
    /// parameter (similar to the way [`parquet_variant::ObjectFieldBuilder`] hides field names).
    pub fn builder_ext<'a>(
        &'a mut self,
        metadata: &'a VariantMetadata<'a>,
    ) -> VariantValueArrayBuilderExt<'a> {
        VariantValueArrayBuilderExt {
            metadata_builder: ReadOnlyMetadataBuilder::new(metadata),
            value_builder: self,
        }
    }
}

/// Builder-specific state for array building that manages array-level offsets and nulls. See
/// [`VariantBuilderExt`] for details.
#[derive(Debug)]
pub struct ValueArrayBuilderState<'a> {
    value_offsets: &'a mut Vec<usize>,
    nulls: &'a mut NullBufferBuilder,
}

// All changes are pending until finalized
impl BuilderSpecificState for ValueArrayBuilderState<'_> {
    fn finish(
        &mut self,
        _metadata_builder: &mut dyn MetadataBuilder,
        value_builder: &mut ValueBuilder,
    ) {
        self.value_offsets.push(value_builder.offset());
        self.nulls.append_non_null();
    }
}

/// A thin [`VariantBuilderExt`] wrapper that hides the short-lived (per-row)
/// [`ReadOnlyMetadataBuilder`] instances that [`VariantValueArrayBuilder`] requires.
pub struct VariantValueArrayBuilderExt<'a> {
    metadata_builder: ReadOnlyMetadataBuilder<'a>,
    value_builder: &'a mut VariantValueArrayBuilder,
}

impl<'a> VariantValueArrayBuilderExt<'a> {
    /// Creates a new instance from a metadata builder and a reference to a variant value builder.
    pub fn new(
        metadata_builder: ReadOnlyMetadataBuilder<'a>,
        value_builder: &'a mut VariantValueArrayBuilder,
    ) -> Self {
        Self {
            metadata_builder,
            value_builder,
        }
    }
}

impl VariantBuilderExt for VariantValueArrayBuilderExt<'_> {
    type State<'b>
        = ValueArrayBuilderState<'b>
    where
        Self: 'b;

    /// Appending NULL produces `Variant::Null`, because the `value` column of an unshredded variant
    /// is non-nullable. Use [`VariantValueArrayBuilder::append_null`] for a shredded column.
    fn append_null(&mut self) {
        self.append_value(Variant::Null);
    }

    fn append_value<'m, 'v>(&mut self, value: impl Into<Variant<'m, 'v>>) {
        let state = self.value_builder.parent_state(&mut self.metadata_builder);
        ValueBuilder::append_variant_bytes(state, value.into());
    }

    fn try_new_list(&mut self) -> Result<ListBuilder<'_, Self::State<'_>>, ArrowError> {
        let state = self.value_builder.parent_state(&mut self.metadata_builder);
        Ok(ListBuilder::new(state, false))
    }

    fn try_new_object(&mut self) -> Result<ObjectBuilder<'_, Self::State<'_>>, ArrowError> {
        let state = self.value_builder.parent_state(&mut self.metadata_builder);
        Ok(ObjectBuilder::new(state, false))
    }
}

fn binary_view_array_from_buffers(buffer: Vec<u8>, offsets: Vec<usize>) -> BinaryViewArray {
    // Each builder records the current buffer length after appending a row, so offsets are
    // monotonically increasing and bounded by the final buffer length.
    assert!(buffer.len() < u32::MAX as usize);

    let buffer = Buffer::from(buffer);
    let mut views = Vec::with_capacity(offsets.len());
    let mut start = 0_usize;
    for end in offsets {
        views.push(make_view(&buffer[start..end], 0, start as u32));
        start = end;
    }

    // SAFETY: `make_view` constructs every view from an in-bounds slice of buffer 0, and there
    // are no nulls. The buffer length check above guarantees every offset fits in a `u32`.
    unsafe { BinaryViewArray::new_unchecked(views.into(), vec![buffer].into(), None) }
}

/// A [`BinaryArray`] owning `buffer`, whose rows end at `offsets`.
///
/// # Errors
///
/// Returns [`ArrowError::OffsetOverflowError`] when `buffer` is too long for `i32` offsets.
fn binary_array_from_buffers(
    buffer: Vec<u8>,
    offsets: Vec<usize>,
) -> Result<BinaryArray, ArrowError> {
    let len = buffer.len();
    let offset = |end: usize| i32::try_from(end).map_err(|_| ArrowError::OffsetOverflowError(len));
    let offsets = std::iter::once(Ok(0))
        .chain(offsets.into_iter().map(offset))
        .collect::<Result<Vec<i32>, _>>()?;
    BinaryArray::try_new(
        OffsetBuffer::new(offsets.into()),
        Buffer::from_vec(buffer),
        None,
    )
}

#[cfg(test)]
mod test {
    use super::*;
    use arrow::array::{Array, AsArray};
    use parquet_variant::{ShortString, Variant};

    /// Appends rows covering primitives, nulls, duplicate and reverse-ordered object keys, nested
    /// repeated keys, lists, and empty containers.
    fn append_mixed_rows(builder: &mut VariantArrayBuilder, tag: i64) {
        builder.append_variant(Variant::from(tag));
        builder.append_null();
        builder
            .new_object()
            .with_field("z", tag)
            .with_field("a", "first")
            .with_field("z", "last wins")
            .finish();
        {
            let mut obj = builder.new_object();
            let mut inner = obj.new_object("outer");
            inner.insert("z", 1.5f64);
            inner.insert("a", f64::NAN);
            inner.finish();
            obj.new_list("items")
                .with_value(i64::MIN)
                .with_value(u8::MAX as i32)
                .finish();
            obj.new_object("empty").finish();
            obj.insert("a", Variant::Null);
            obj.finish();
        }
        builder.new_list().finish();
        builder.append_variant(Variant::from("x".repeat(70).as_str()));
    }

    /// Each row's validity and `metadata`/`value` bytes, read through whichever binary type the
    /// children use.
    fn rows(array: &VariantArray) -> Vec<Option<(Vec<u8>, Vec<u8>)>> {
        let bytes = |column: &ArrayRef, row: usize| match column.data_type() {
            DataType::Binary => column.as_binary::<i32>().value(row).to_vec(),
            DataType::BinaryView => column.as_binary_view().value(row).to_vec(),
            other => panic!("unexpected child type {other}"),
        };
        (0..array.len())
            .map(|row| {
                array.is_valid(row).then(|| {
                    (
                        bytes(array.metadata_column(), row),
                        bytes(array.value_column(), row),
                    )
                })
            })
            .collect()
    }

    #[test]
    fn test_build_binary_matches_build() {
        let fill = |builder: &mut VariantArrayBuilder| {
            append_mixed_rows(builder, 1);
            append_mixed_rows(builder, 2);
        };
        let (mut view, mut binary) = (VariantArrayBuilder::new(0), VariantArrayBuilder::new(0));
        fill(&mut view);
        fill(&mut binary);
        let view = view.build();
        let binary = binary.build_binary().unwrap();

        assert_eq!(view.metadata_column().data_type(), &DataType::BinaryView);
        assert_eq!(binary.metadata_column().data_type(), &DataType::Binary);
        assert_eq!(binary.value_column().data_type(), &DataType::Binary);
        assert!(binary.metadata_column().nulls().is_none());
        assert!(binary.value_column().nulls().is_none());
        assert_eq!(rows(&binary), rows(&view));
        assert_eq!(binary.nulls(), view.nulls());
        assert_eq!(binary.value(2), view.value(2));

        // Without null rows neither completion carries a validity buffer.
        let (mut view, mut binary) = (VariantArrayBuilder::new(0), VariantArrayBuilder::new(0));
        view.append_variant(Variant::from(7i8));
        binary.append_variant(Variant::from(7i8));
        let (view, binary) = (view.build(), binary.build_binary().unwrap());
        assert!(view.nulls().is_none() && binary.nulls().is_none());
        assert_eq!(rows(&binary), rows(&view));

        let empty = VariantArrayBuilder::new(0).build_binary().unwrap();
        assert_eq!(empty.len(), 0);
    }

    #[test]
    fn test_last_value_bytes() {
        let mut builder = VariantArrayBuilder::new(0);
        assert_eq!(builder.last_value_bytes(), None);
        builder
            .new_object()
            .with_field("b", 1i32)
            .with_field("a", 2i32)
            .finish();
        let first = builder
            .last_value_bytes()
            .map(|(m, v)| (m.to_vec(), v.to_vec()));
        builder.append_variant(Variant::from("tail"));
        let second = builder
            .last_value_bytes()
            .map(|(m, v)| (m.to_vec(), v.to_vec()));
        builder.append_null();
        assert_eq!(builder.last_value_bytes(), None);

        assert_eq!(rows(&builder.build()), vec![first, second, None]);
    }

    /// Asserts every piece of builder state equals its state at `checkpoint`.
    fn assert_at(builder: &VariantArrayBuilder, expected: &VariantArrayBuilderSnapshot) {
        assert_eq!(&VariantArrayBuilderSnapshot::of(builder), expected);
    }

    #[derive(Debug, PartialEq)]
    struct VariantArrayBuilderSnapshot {
        nulls_len: usize,
        nulls_bitmap: Option<Vec<u8>>,
        metadata_offsets: Vec<usize>,
        value_offsets: Vec<usize>,
        metadata: Vec<u8>,
        value: Vec<u8>,
    }

    impl VariantArrayBuilderSnapshot {
        fn of(builder: &VariantArrayBuilder) -> Self {
            Self {
                nulls_len: builder.nulls.len(),
                nulls_bitmap: builder.nulls.as_slice().map(<[u8]>::to_vec),
                metadata_offsets: builder.metadata_offsets.clone(),
                value_offsets: builder.value_offsets.clone(),
                metadata: builder.metadata_builder.as_bytes().to_vec(),
                value: builder.value_builder.as_bytes().to_vec(),
            }
        }
    }

    /// Appends rows to be rolled back, ending with a partial object that is dropped unfinished
    /// and a failed nested insert.
    fn append_discarded_rows(builder: &mut VariantArrayBuilder) {
        append_mixed_rows(builder, 99);
        builder.append_nulls(9);
        {
            let mut obj = builder.new_object();
            obj.insert("never", "kept");
            obj.new_object("nested").with_field("deep", 1i32).finish();
            // dropped without finish
        }
        {
            let mut obj = builder.new_object().with_validate_unique_fields(true);
            obj.insert("dup", 1i32);
            obj.new_list("list").with_value(1i32).finish();
            assert!(obj.try_insert("dup", 2i32).is_err());
            // the object is abandoned after the failed insert
        }
    }

    #[test]
    fn test_rollback_restores_checkpoint() {
        // Checkpoints at an empty builder, after valid rows only, and after a null row.
        type Prefix = fn(&mut VariantArrayBuilder);
        let prefixes: [Prefix; 3] = [
            |_| {},
            |b| b.new_object().with_field("k", 1i32).finish(),
            |b| append_mixed_rows(b, 5),
        ];
        for prefix in prefixes {
            let mut clean = VariantArrayBuilder::new(0);
            prefix(&mut clean);
            let mut builder = VariantArrayBuilder::new(0);
            prefix(&mut builder);

            let checkpoint = builder.checkpoint();
            let snapshot = VariantArrayBuilderSnapshot::of(&builder);
            append_discarded_rows(&mut builder);
            builder.rollback(checkpoint);
            assert_at(&builder, &snapshot);
            assert_eq!(builder.checkpoint(), checkpoint);

            // Rolling back twice in a row is the same as once.
            append_discarded_rows(&mut builder);
            builder.rollback(checkpoint);
            assert_at(&builder, &snapshot);

            for b in [&mut builder, &mut clean] {
                b.new_object()
                    .with_field("never", "after")
                    .with_field("k", 2i32)
                    .finish();
                b.append_variant(Variant::from(3i64));
            }
            let (built, expected) = (
                builder.build_binary().unwrap(),
                clean.build_binary().unwrap(),
            );
            assert_eq!(rows(&built), rows(&expected));
            assert_eq!(built.nulls(), expected.nulls());
            assert_eq!(built.inner().to_data(), expected.inner().to_data());
        }
    }

    #[test]
    #[should_panic(expected = "ahead of this builder")]
    fn test_rollback_rejects_checkpoint_ahead_of_builder() {
        let mut ahead = VariantArrayBuilder::new(0);
        ahead.append_variant(Variant::from(1i32));
        let checkpoint = ahead.checkpoint();
        VariantArrayBuilder::new(0).rollback(checkpoint);
    }

    /// Test that both the metadata and value buffers are non nullable
    #[test]
    fn test_variant_array_builder_non_nullable() {
        let mut builder = VariantArrayBuilder::new(10);

        builder.extend([
            None, // should not panic
            Some(Variant::from(42_i32)),
        ]);

        let variant_array = builder.build();

        assert_eq!(variant_array.len(), 2);
        assert!(variant_array.is_null(0));
        assert!(!variant_array.is_null(1));
        assert_eq!(variant_array.value(1), Variant::from(42i32));

        // the metadata and value fields of non shredded variants should not be null
        assert!(variant_array.metadata_column().nulls().is_none());
        assert!(variant_array.value_column().nulls().is_none());
        let DataType::Struct(fields) = variant_array.data_type() else {
            panic!("Expected VariantArray to have Struct data type");
        };
        for field in fields {
            assert!(
                !field.is_nullable(),
                "Field {} should be non-nullable",
                field.name()
            );
        }
    }

    /// Test using appending variants to the array builder
    #[test]
    fn test_variant_array_builder() {
        let mut builder = VariantArrayBuilder::new(10);
        builder.append_null(); // should not panic
        builder.append_variant(Variant::from(42i32));

        // make an object in the next row
        builder.new_object().with_field("foo", "bar").finish();

        // append a new list
        builder
            .new_list()
            .with_value(Variant::from(1i32))
            .with_value(Variant::from(2i32))
            .finish();
        let variant_array = builder.build();

        assert_eq!(variant_array.len(), 4);
        assert!(variant_array.is_null(0));
        assert!(!variant_array.is_null(1));
        assert_eq!(variant_array.value(1), Variant::from(42i32));
        assert!(!variant_array.is_null(2));
        let variant = variant_array.value(2);
        let variant = variant.as_object().expect("variant to be an object");
        assert_eq!(variant.get("foo").unwrap(), Variant::from("bar"));
        assert!(!variant_array.is_null(3));
        let variant = variant_array.value(3);
        let list = variant.as_list().expect("variant to be a list");
        assert_eq!(list.len(), 2);
    }

    #[test]
    fn test_variant_array_builder_append_nulls() {
        let mut builder = VariantArrayBuilder::new(6);
        builder.append_variant(Variant::from(1i32));
        builder.append_nulls(0); // should be a no-op
        builder.append_nulls(3);
        builder.append_variant(Variant::from(2i32));

        let variant_array = builder.build();

        assert_eq!(variant_array.len(), 5);
        assert_eq!(variant_array.value(0), Variant::from(1i32));
        assert!(variant_array.is_null(1));
        assert!(variant_array.is_null(2));
        assert!(variant_array.is_null(3));
        assert_eq!(variant_array.value(4), Variant::from(2i32));
    }

    #[test]
    fn test_extend_variant_array_builder() {
        let mut b = VariantArrayBuilder::new(3);
        b.extend([None, Some(Variant::Null), Some(Variant::from("norm"))]);

        let variant_array = b.build();

        assert_eq!(variant_array.len(), 3);
        assert!(variant_array.is_null(0));
        assert_eq!(variant_array.value(1), Variant::Null);
        assert_eq!(
            variant_array.value(2),
            Variant::ShortString(ShortString::try_new("norm").unwrap())
        );
    }

    #[test]
    fn test_variant_value_array_builder_basic() {
        let mut builder = VariantValueArrayBuilder::new(10);

        // Append some values
        builder.append_value(Variant::from(42i32));
        builder.append_null();
        builder.append_value(Variant::from("hello"));

        let value_array = builder.build().unwrap();
        assert_eq!(value_array.len(), 3);
    }

    #[test]
    fn test_variant_value_array_builder_try_with_capacity() {
        let mut builder = VariantValueArrayBuilder::try_with_capacity(2, 64).unwrap();
        builder.append_value(Variant::from("hello"));
        builder.append_null();
        let value_array = builder.build().unwrap();
        assert_eq!(value_array.len(), 2);
        assert!(value_array.is_null(1));

        let err = VariantValueArrayBuilder::try_with_capacity(1, usize::MAX).unwrap_err();
        assert!(matches!(err, ArrowError::MemoryError(_)), "{err}");
    }

    #[test]
    fn test_variant_value_array_builder_with_objects() {
        // Populate a variant array with objects
        let mut builder = VariantArrayBuilder::new(3);
        builder
            .new_object()
            .with_field("name", "Alice")
            .with_field("age", 30i32)
            .finish();

        builder
            .new_object()
            .with_field("name", "Bob")
            .with_field("age", 42i32)
            .with_field("city", "Wonderland")
            .finish();

        builder
            .new_object()
            .with_field("name", "Charlie")
            .with_field("age", 1i32)
            .finish();

        let array = builder.build();

        // Copy (some of) the objects over to the value array builder
        //
        // NOTE: Because we will reuse the metadata column, we cannot reorder rows. We can only
        // filter or manipulate values within a row.
        let mut value_builder = VariantValueArrayBuilder::new(3);

        // straight copy
        value_builder.append_value(array.value(0));

        // filtering fields takes more work because we need to manually create an object builder
        let value = array.value(1);
        let mut builder = value_builder.builder_ext(value.metadata());
        builder
            .new_object()
            .with_field("name", value.get_object_field("name").unwrap())
            .with_field("age", value.get_object_field("age").unwrap())
            .finish();

        // same bytes, but now nested and duplicated inside a list
        let value = array.value(2);
        let mut builder = value_builder.builder_ext(value.metadata());
        builder
            .new_list()
            .with_value(value.clone())
            .with_value(value.clone())
            .finish();

        let array2 = VariantArray::from_parts(
            array.metadata_column().clone(),
            Arc::new(value_builder.build().unwrap()),
            None,
            None,
        );

        assert_eq!(array2.len(), 3);
        assert_eq!(array.value(0), array2.value(0));

        assert_eq!(
            array.value(1).get_object_field("name"),
            array2.value(1).get_object_field("name")
        );
        assert_eq!(
            array.value(1).get_object_field("age"),
            array2.value(1).get_object_field("age")
        );

        assert_eq!(array.value(2), array2.value(2).get_list_element(0).unwrap());
        assert_eq!(array.value(2), array2.value(2).get_list_element(1).unwrap());
    }
}
