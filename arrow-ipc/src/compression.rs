// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::CompressionType;
use arrow_buffer::Buffer;
use arrow_schema::ArrowError;
use flatbuffers::FlatBufferBuilder;

const LENGTH_NO_COMPRESSED_DATA: i64 = -1;
const LENGTH_OF_PREFIX_DATA: i64 = 8;
const DEFAULT_ZSTD_COMPRESSION_LEVEL: i32 = 3;

/// Additional context that may be needed for compression.
///
/// In the case of zstd, this will contain the zstd context, which can be reused between subsequent
/// compression calls to avoid the performance overhead of initialising a new context for every
/// compression. In the case of lz4, this will contain the lz4 frame encoder, whose hash table and
/// block buffers are likewise reused. Also holds a [`FlatBufferBuilder`] that is reused across
/// IPC writes.
#[derive(Default)]
pub struct IpcWriteContext {
    scratch: Vec<u8>,
    /// Reused output for compressing one body buffer. A codec reserves its
    /// worst-case bound here once, and each encoded buffer copies out only
    /// its compressed bytes.
    compression_scratch: Vec<u8>,
    reserve_scratch: bool,
    fbb: FlatBufferBuilder<'static>,
    /// The zstd compressor and the level it was created for.
    #[cfg(feature = "zstd")]
    compressor: Option<(i32, zstd::bulk::Compressor<'static>)>,
    #[cfg(feature = "lz4")]
    lz4_compressor: Option<Lz4Compressor>,
}

impl IpcWriteContext {
    /// Get a mutable reference to the [`FlatBufferBuilder`] that is reused across IPC writes.
    pub(crate) fn mut_fbb(&mut self) -> &mut FlatBufferBuilder<'static> {
        &mut self.fbb
    }

    /// Set whether the scratch buffer capacity should be reserved after each encode for reuse
    /// on the next call. Set to `false` for the final batch in a sequence to avoid a
    /// pointless allocation. by default, this is set to `false`.
    pub fn set_reserve_scratch(&mut self, reserve: bool) {
        self.reserve_scratch = reserve;
    }
    /// Reserve the scratch buffer capacity for reuse on the next call. This is a no-op if
    /// `reserve_scratch` is set to `false`.
    pub(crate) fn reserve_scratch_with_capacity(&mut self, additional: usize) {
        if self.reserve_scratch {
            self.scratch.reserve(additional);
        }
    }
    /// Returns the heap bytes this context retains for the next encode: the scratch and
    /// compression scratch buffers' capacity and, with zstd, the compressor's current
    /// context size.
    ///
    /// Neither the metadata [`FlatBufferBuilder`] nor the lz4 frame encoder reports its
    /// capacity, so a context handed back by
    /// [`crate::writer::StreamEncoder::finish_with_context`] has released both and this count is
    /// complete for such a context.
    pub fn retained_bytes(&mut self) -> usize {
        #[cfg(feature = "zstd")]
        let compressor = self
            .compressor
            .as_mut()
            .map_or(0, |(_, compressor)| compressor.context_mut().sizeof());
        #[cfg(not(feature = "zstd"))]
        let compressor = 0;
        self.scratch
            .capacity()
            .saturating_add(self.compression_scratch.capacity())
            .saturating_add(compressor)
    }

    /// Compresses `input` with `codec` into the reused compression scratch and returns
    /// an exact-length copy of the framed bytes, so no worst-case allocation outlives
    /// the call.
    pub(crate) fn compress_exact(
        &mut self,
        codec: CompressionCodec,
        input: &[u8],
    ) -> Result<Vec<u8>, ArrowError> {
        let mut scratch = std::mem::take(&mut self.compression_scratch);
        scratch.clear();
        let result = codec.compress_to_vec(input, &mut scratch, self);
        let encoded = result.map(|_| scratch.as_slice().to_vec());
        self.compression_scratch = scratch;
        encoded
    }

    /// Replaces the metadata builder with an empty one and drops the lz4 frame encoder,
    /// releasing the allocations [`Self::retained_bytes`] cannot measure.
    pub(crate) fn release_unmeasured(&mut self) {
        self.fbb = FlatBufferBuilder::new();
        #[cfg(feature = "lz4")]
        {
            self.lz4_compressor = None;
        }
    }

    pub(crate) fn scratch(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.scratch)
    }

    #[cfg(feature = "zstd")]
    fn zstd_compressor(&mut self, level: i32) -> &mut zstd::bulk::Compressor<'static> {
        // A context reused by another stream may carry a compressor for a different level.
        if self
            .compressor
            .as_ref()
            .is_some_and(|(created, _)| *created != level)
        {
            self.compressor = None;
        }
        let (_, compressor) = self.compressor.get_or_insert_with(|| {
            (
                level,
                zstd::bulk::Compressor::new(level).expect("can use default compression level"),
            )
        });
        compressor
    }

    #[cfg(feature = "lz4")]
    fn lz4_compressor(&mut self) -> &mut Lz4Compressor {
        self.lz4_compressor.get_or_insert_with(Lz4Compressor::new)
    }
}

impl std::fmt::Debug for IpcWriteContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut ds = f.debug_struct("IpcWriteContext");

        #[cfg(feature = "zstd")]
        ds.field(
            "compressor",
            &self.compressor.as_ref().map(|_| "zstd::bulk::Compressor"),
        );

        #[cfg(feature = "lz4")]
        ds.field(
            "lz4_compressor",
            &self.lz4_compressor.as_ref().map(|_| "Lz4Compressor"),
        );

        ds.finish()
    }
}

/// Deprecated alias for [`IpcWriteContext`].
#[deprecated(since = "59.1.0", note = "Use IpcWriteContext instead")]
pub type CompressionContext = IpcWriteContext;

/// Additional context that may be needed for decompression.
///
/// In the case of zstd, this will contain the zstd decompression context, which can be reused
/// between subsequent decompression calls to avoid the performance overhead of initialising a new
/// context for every decompression.
pub struct DecompressionContext {
    #[cfg(feature = "zstd")]
    decompressor: Option<zstd::bulk::Decompressor<'static>>,
}

impl DecompressionContext {
    pub(crate) fn new() -> Self {
        Default::default()
    }

    #[cfg(feature = "zstd")]
    fn zstd_decompressor(&mut self) -> &mut zstd::bulk::Decompressor<'static> {
        self.decompressor.get_or_insert_with(|| {
            zstd::bulk::Decompressor::new().expect("can create zstd decompressor")
        })
    }
}

#[expect(clippy::derivable_impls)]
impl Default for DecompressionContext {
    fn default() -> Self {
        DecompressionContext {
            #[cfg(feature = "zstd")]
            decompressor: None,
        }
    }
}

impl std::fmt::Debug for DecompressionContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut ds = f.debug_struct("DecompressionContext");

        #[cfg(feature = "zstd")]
        ds.field(
            "decompressor",
            &self
                .decompressor
                .as_ref()
                .map(|_| "zstd::bulk::Decompressor"),
        );

        ds.finish()
    }
}

/// Represents compressing a ipc stream using a particular compression algorithm
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompressionCodec {
    Lz4Frame,
    Zstd(i32),
}

impl TryFrom<CompressionType> for CompressionCodec {
    type Error = ArrowError;

    fn try_from(compression_type: CompressionType) -> Result<Self, ArrowError> {
        match compression_type {
            CompressionType::ZSTD => Ok(CompressionCodec::Zstd(DEFAULT_ZSTD_COMPRESSION_LEVEL)),
            CompressionType::LZ4_FRAME => Ok(CompressionCodec::Lz4Frame),
            other_type => Err(ArrowError::NotYetImplemented(format!(
                "compression type {other_type:?} not supported "
            ))),
        }
    }
}

impl CompressionCodec {
    /// Creates a [`CompressionCodec`] with an explicit compression level.
    ///
    /// The level is used for [`CompressionType::ZSTD`].
    /// [`CompressionType::LZ4_FRAME`] does not yet support compression levels
    /// and ignores this value. Returns an error for unsupported compression
    /// types.
    pub(crate) fn try_new_with_compression_level(
        compression_type: CompressionType,
        compression_level: i32,
    ) -> Result<Self, ArrowError> {
        match compression_type {
            CompressionType::ZSTD => Ok(CompressionCodec::Zstd(compression_level)),
            CompressionType::LZ4_FRAME => Ok(CompressionCodec::Lz4Frame),
            other_type => Err(ArrowError::NotYetImplemented(format!(
                "compression type {other_type:?} not supported "
            ))),
        }
    }

    /// Compresses the data in `input` to `output` and appends the
    /// data using the specified compression mechanism.
    ///
    /// returns the number of bytes written to the stream
    ///
    /// Writes this format to output:
    /// ```text
    /// [8 bytes]:         uncompressed length
    /// [remaining bytes]: compressed data stream
    /// ```
    pub(crate) fn compress_to_vec(
        &self,
        input: &[u8],
        output: &mut Vec<u8>,
        context: &mut IpcWriteContext,
    ) -> Result<usize, ArrowError> {
        let uncompressed_data_len = input.len();
        let original_output_len = output.len();

        if input.is_empty() {
            // empty input, nothing to do
        } else {
            // write compressed data directly into the output buffer
            output.extend_from_slice(&(uncompressed_data_len as i64).to_le_bytes());
            self.compress(input, output, context)?;

            let compression_len = output.len() - original_output_len;
            if compression_len > uncompressed_data_len {
                // length of compressed data was larger than
                // uncompressed data, use the uncompressed data with
                // length -1 to indicate that we don't compress the
                // data
                output.truncate(original_output_len);
                output.extend_from_slice(&LENGTH_NO_COMPRESSED_DATA.to_le_bytes());
                output.extend_from_slice(input);
            }
        }
        Ok(output.len() - original_output_len)
    }

    /// Decompresses the input into a [`Buffer`]
    ///
    /// The input should look like:
    /// ```text
    /// [8 bytes]:         uncompressed length
    /// [remaining bytes]: compressed data stream
    /// ```
    pub(crate) fn decompress_to_buffer(
        &self,
        input: &Buffer,
        context: &mut DecompressionContext,
    ) -> Result<Buffer, ArrowError> {
        // read the first 8 bytes to determine if the data is
        // compressed
        let decompressed_length = read_uncompressed_size(input)?;
        let buffer = if decompressed_length == 0 {
            // empty
            Buffer::from([])
        } else if decompressed_length == LENGTH_NO_COMPRESSED_DATA {
            // no compression
            input.slice(LENGTH_OF_PREFIX_DATA as usize)
        } else if let Ok(decompressed_length) = usize::try_from(decompressed_length) {
            // decompress data using the codec
            let input_data = &input[(LENGTH_OF_PREFIX_DATA as usize)..];
            let v = self.decompress(input_data, decompressed_length, context)?;
            Buffer::from_vec(v)
        } else {
            return Err(ArrowError::IpcError(format!(
                "Invalid uncompressed length: {decompressed_length}"
            )));
        };
        Ok(buffer)
    }

    /// Compress the data in input buffer and write to output buffer
    /// using the specified compression
    fn compress(
        &self,
        input: &[u8],
        output: &mut Vec<u8>,
        context: &mut IpcWriteContext,
    ) -> Result<(), ArrowError> {
        match self {
            CompressionCodec::Lz4Frame => compress_lz4(input, output, context),
            CompressionCodec::Zstd(level) => compress_zstd(input, output, context, *level),
        }
    }

    /// Decompress the data in input buffer and write to output buffer
    /// using the specified compression
    fn decompress(
        &self,
        input: &[u8],
        decompressed_size: usize,
        context: &mut DecompressionContext,
    ) -> Result<Vec<u8>, ArrowError> {
        let ret = match self {
            CompressionCodec::Lz4Frame => decompress_lz4(input, decompressed_size)?,
            CompressionCodec::Zstd(_) => decompress_zstd(input, decompressed_size, context)?,
        };
        if ret.len() != decompressed_size {
            return Err(ArrowError::IpcError(format!(
                "Expected decompressed length of {decompressed_size} got {}",
                ret.len()
            )));
        }
        Ok(ret)
    }
}

/// Reusable lz4 frame compressor, the lz4 counterpart of `zstd::bulk::Compressor`.
///
/// `lz4_flex` has no bulk frame API, so this wraps a [`lz4_flex::frame::FrameEncoder`] whose hash
/// table and block buffers are retained across calls to [`Self::compress_to_buffer`].
#[cfg(feature = "lz4")]
struct Lz4Compressor {
    encoder: lz4_flex::frame::FrameEncoder<Vec<u8>>,
}

#[cfg(feature = "lz4")]
impl Lz4Compressor {
    fn new() -> Self {
        // Pin the block size: with `BlockSize::Auto` the first buffer written would fix it for
        // every subsequent frame of the reused encoder. 256KB keeps large buffers as fast as
        // with bigger blocks while the encoder retains only ~0.5MB of buffers.
        let frame_info =
            lz4_flex::frame::FrameInfo::new().block_size(lz4_flex::frame::BlockSize::Max256KB);
        Self {
            encoder: lz4_flex::frame::FrameEncoder::with_frame_info(frame_info, Vec::new()),
        }
    }

    /// Compresses `input` as a single lz4 frame appended to `output`.
    fn compress_to_buffer(&mut self, input: &[u8], output: &mut Vec<u8>) -> Result<(), ArrowError> {
        use std::io::Write;
        // The encoder skips the frame header on empty input once it has written a frame.
        debug_assert!(!input.is_empty());
        // Lend `output` to the encoder so that the frame is written straight into it.
        std::mem::swap(self.encoder.get_mut(), output);
        let result = self
            .encoder
            .write_all(input)
            .map_err(ArrowError::from)
            .and_then(|()| {
                self.encoder
                    .try_finish()
                    .map_err(|e| ArrowError::ExternalError(Box::new(e)))
            });
        std::mem::swap(self.encoder.get_mut(), output);
        if result.is_err() {
            // The encoder may be left mid-frame, start from a fresh one next time.
            *self = Self::new();
        }
        result
    }
}

#[cfg(feature = "lz4")]
fn compress_lz4(
    input: &[u8],
    output: &mut Vec<u8>,
    context: &mut IpcWriteContext,
) -> Result<(), ArrowError> {
    context.lz4_compressor().compress_to_buffer(input, output)
}

#[cfg(not(feature = "lz4"))]
fn compress_lz4(
    _input: &[u8],
    _output: &mut Vec<u8>,
    _context: &mut IpcWriteContext,
) -> Result<(), ArrowError> {
    Err(ArrowError::InvalidArgumentError(
        "lz4 IPC compression requires the lz4 feature".to_string(),
    ))
}

#[cfg(feature = "lz4")]
fn decompress_lz4(input: &[u8], decompressed_size: usize) -> Result<Vec<u8>, ArrowError> {
    use std::io::Read;
    let mut output = Vec::with_capacity(decompressed_size.min(crate::reader::MAX_PREALLOC_BYTES));
    let mut decoder = lz4_flex::frame::FrameDecoder::new(input);
    decoder
        .by_ref()
        .take(decompressed_size as u64)
        .read_to_end(&mut output)?;

    // Probe without growing `output` to reject data exceeding the advertised size.
    if decoder.read(&mut [0])? != 0 {
        return Err(ArrowError::IpcError(format!(
            "LZ4 decompressed buffer exceeds advertised size of {decompressed_size}"
        )));
    }
    Ok(output)
}

#[cfg(not(feature = "lz4"))]
fn decompress_lz4(_input: &[u8], _decompressed_size: usize) -> Result<Vec<u8>, ArrowError> {
    Err(ArrowError::InvalidArgumentError(
        "lz4 IPC decompression requires the lz4 feature".to_string(),
    ))
}

#[cfg(feature = "zstd")]
fn compress_zstd(
    input: &[u8],
    output: &mut Vec<u8>,
    context: &mut IpcWriteContext,
    level: i32,
) -> Result<(), ArrowError> {
    let start = output.len();
    output.reserve(zstd::zstd_safe::compress_bound(input.len()));

    let mut cursor = std::io::Cursor::new(output);
    cursor.set_position(start as u64);
    context
        .zstd_compressor(level)
        .compress_to_buffer(input, &mut cursor)?;

    Ok(())
}

#[cfg(not(feature = "zstd"))]
fn compress_zstd(
    _input: &[u8],
    _output: &mut Vec<u8>,
    _context: &mut IpcWriteContext,
    _level: i32,
) -> Result<(), ArrowError> {
    Err(ArrowError::InvalidArgumentError(
        "zstd IPC compression requires the zstd feature".to_string(),
    ))
}

#[cfg(feature = "zstd")]
fn decompress_zstd(
    input: &[u8],
    decompressed_size: usize,
    context: &mut DecompressionContext,
) -> Result<Vec<u8>, ArrowError> {
    if decompressed_size > crate::reader::MAX_PREALLOC_BYTES {
        // The bulk decompressor writes into a buffer reserved up front, so stream instead.
        use std::io::Read;
        let mut output =
            Vec::with_capacity(decompressed_size.min(crate::reader::MAX_PREALLOC_BYTES));
        let mut decoder = zstd::stream::read::Decoder::with_buffer(input)?;
        decoder
            .by_ref()
            .take(decompressed_size as u64)
            .read_to_end(&mut output)?;

        // Probe without growing `output` to reject data exceeding the advertised size.
        if decoder.read(&mut [0])? != 0 {
            return Err(ArrowError::IpcError(format!(
                "ZSTD decompressed buffer exceeds advertised size of {decompressed_size}"
            )));
        }
        return Ok(output);
    }
    let output = context
        .zstd_decompressor()
        .decompress(input, decompressed_size)?;
    Ok(output)
}

#[cfg(not(feature = "zstd"))]
fn decompress_zstd(
    _input: &[u8],
    _decompressed_size: usize,
    _context: &mut DecompressionContext,
) -> Result<Vec<u8>, ArrowError> {
    Err(ArrowError::InvalidArgumentError(
        "zstd IPC decompression requires the zstd feature".to_string(),
    ))
}

/// Get the uncompressed length
/// Notes:
///   LENGTH_NO_COMPRESSED_DATA: indicate that the data that follows is not compressed
///    0: indicate that there is no data
///   positive number: indicate the uncompressed length for the following data
/// Returns an error if the input buffer is shorter than 8 bytes
#[inline]
fn read_uncompressed_size(buffer: &[u8]) -> Result<i64, ArrowError> {
    let len_buffer = buffer.get(..LENGTH_OF_PREFIX_DATA as usize).ok_or_else(|| {
        ArrowError::IpcError(format!(
            "Compressed IPC buffer is too short: expected at least {LENGTH_OF_PREFIX_DATA} bytes, got {}",
            buffer.len()
        ))
    })?;
    Ok(i64::from_le_bytes(len_buffer.try_into().unwrap()))
}

#[cfg(test)]
mod tests {
    #[test]
    #[cfg(feature = "lz4")]
    fn test_lz4_compression() {
        let input_bytes = b"hello lz4";
        let codec = super::CompressionCodec::Lz4Frame;
        let mut output_bytes: Vec<u8> = Vec::new();
        codec
            .compress(input_bytes, &mut output_bytes, &mut Default::default())
            .unwrap();
        let result = codec
            .decompress(
                output_bytes.as_slice(),
                input_bytes.len(),
                &mut Default::default(),
            )
            .unwrap();
        assert_eq!(input_bytes, result.as_slice());
    }

    #[test]
    #[cfg(feature = "lz4")]
    fn test_lz4_decompression_rejects_output_exceeding_advertised_size() {
        let input_bytes = b"hello lz4";
        let codec = super::CompressionCodec::Lz4Frame;
        let mut compressed = Vec::new();
        codec
            .compress(input_bytes, &mut compressed, &mut Default::default())
            .unwrap();

        let err = codec
            .decompress(&compressed, input_bytes.len() - 1, &mut Default::default())
            .expect_err("output larger than the advertised size should fail");

        assert!(
            err.to_string().contains("exceeds advertised size"),
            "unexpected error: {err}"
        );
    }

    #[test]
    #[cfg(feature = "lz4")]
    fn test_lz4_compression_multiple_frames() {
        let codec = super::CompressionCodec::Lz4Frame;
        let mut context = super::IpcWriteContext::default();
        // Spans several 256KB blocks, followed by a smaller frame.
        let large: Vec<u8> = (0..200_000u32)
            .flat_map(|i| (i % 1000).to_le_bytes())
            .collect();
        let small = b"hello lz4".to_vec();
        for input in [&large, &small, &large] {
            let mut output = b"prefix".to_vec();
            codec.compress(input, &mut output, &mut context).unwrap();
            assert_eq!(&output[..6], b"prefix");
            let result = codec
                .decompress(&output[6..], input.len(), &mut Default::default())
                .unwrap();
            assert_eq!(input, &result);
        }
    }

    #[test]
    #[cfg(feature = "zstd")]
    fn test_zstd_compression() {
        let input_bytes = b"hello zstd";
        let codec = super::CompressionCodec::Zstd(super::DEFAULT_ZSTD_COMPRESSION_LEVEL);
        let mut output_bytes: Vec<u8> = Vec::new();
        codec
            .compress(input_bytes, &mut output_bytes, &mut Default::default())
            .unwrap();
        let result = codec
            .decompress(
                output_bytes.as_slice(),
                input_bytes.len(),
                &mut Default::default(),
            )
            .unwrap();
        assert_eq!(input_bytes, result.as_slice());
    }

    /// A buffer larger than `MAX_PREALLOC_BYTES` round-trips, and a size its data does not back fails.
    #[test]
    #[cfg(any(feature = "lz4", feature = "zstd"))]
    fn test_decompression_beyond_prealloc() {
        let input = vec![7u8; crate::reader::MAX_PREALLOC_BYTES + 2];
        for codec in [
            #[cfg(feature = "lz4")]
            super::CompressionCodec::Lz4Frame,
            #[cfg(feature = "zstd")]
            super::CompressionCodec::Zstd(super::DEFAULT_ZSTD_COMPRESSION_LEVEL),
        ] {
            let mut compressed = Vec::new();
            codec
                .compress(&input, &mut compressed, &mut Default::default())
                .unwrap();
            let decompress = |len| codec.decompress(&compressed, len, &mut Default::default());
            assert_eq!(decompress(input.len()).unwrap(), input, "{codec:?}");
            assert!(decompress(input.len() - 1).is_err(), "{codec:?}");
            assert!(decompress(usize::MAX).is_err(), "{codec:?}");
        }
    }

    // Compressing through the context yields compress_to_vec's exact bytes in an
    // exact-length buffer, and the context keeps (and reports) the reused scratch.
    #[test]
    #[cfg(feature = "zstd")]
    fn test_compress_exact_matches_compress_to_vec_without_slack() {
        let input: Vec<u8> = (0..4096_u32).flat_map(|i| (i % 17).to_le_bytes()).collect();
        let codec = super::CompressionCodec::Zstd(super::DEFAULT_ZSTD_COMPRESSION_LEVEL);
        let mut expected = Vec::new();
        codec
            .compress_to_vec(&input, &mut expected, &mut Default::default())
            .unwrap();

        let mut context = super::IpcWriteContext::default();
        let encoded = context.compress_exact(codec, &input).unwrap();

        assert_eq!(encoded, expected);
        assert_eq!(encoded.capacity(), encoded.len());
        assert!(context.retained_bytes() >= zstd::zstd_safe::compress_bound(input.len()));
    }

    #[test]
    fn test_read_uncompressed_size_rejects_short_prefix() {
        let err = super::read_uncompressed_size(&[1, 2, 3, 4, 5, 6, 7])
            .expect_err("short compressed IPC prefix should return an error");

        assert!(
            err.to_string()
                .contains("Compressed IPC buffer is too short"),
            "unexpected error: {err}"
        );
    }

    #[test]
    #[cfg(feature = "lz4")]
    fn test_compress_to_vec_writes_8_byte_length_prefix() {
        // The length prefix must always be 8 bytes (i64),
        // even on platforms where `usize` is narrower (e.g. wasm32).
        let input_bytes = vec![42u8; 132];
        let codec = super::CompressionCodec::Lz4Frame;
        let mut output_bytes: Vec<u8> = Vec::new();
        codec
            .compress_to_vec(&input_bytes, &mut output_bytes, &mut Default::default())
            .unwrap();

        let prefix: [u8; 8] = output_bytes[..8].try_into().unwrap();
        assert_eq!(i64::from_le_bytes(prefix), input_bytes.len() as i64);
    }
}
