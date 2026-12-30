/**
 * Public barrel exports for the `src/audio/` feature module.
 */

export {
  YT_PLAYER_STATE,
  YouTubeBackgroundPlayer,
  fetchYouTubeOEmbed,
  mapYouTubePlayerState,
  parseYouTubeTimestamp,
  parseYouTubeUrl,
  shouldSeekVideoForDrift,
} from './youtube';
export type {
  BackgroundPlayerOptions,
  LoadVideoOptions,
  YouTubeOEmbedMetadata,
} from './youtube';

export {
  RollingTabCapture,
  isTabAudioCaptureSupported,
  openYouTubeCapturePopup,
} from './tabCapture';
export type { RollingTabCaptureOptions, TabCaptureMode } from './tabCapture';

export {
  OverlapAddStitcher,
  createCrossfadeWindow,
  downsampleStereoTo16kMono,
} from './overlapAdd';
export type { StitchedStereoSlice } from './overlapAdd';

export {
  ChunkSeparator,
  IOS_SAFE_MODE_DIAGNOSTIC,
  detectSeparationProfile,
  isAndroidDevice,
  isIosDevice,
  isSafariDesktop,
  isWebGpuAvailable,
  separateMidSideChunk,
} from './separator';
export type {
  SeparationGpuEngine,
  SeparationGpuPrecision,
  SeparationProfile,
  SeparatorInitOptions,
  SeparatorStatus,
} from './separator';
export { createOnnxSessionWithFallback } from './separation.worker';
export type {
  OnnxSessionCreateOptions,
  OnnxSessionFallbackResult,
  SeparationWorkerRequest,
  SeparationWorkerResponse,
} from './separation.worker';

export { MDX_SHAPE_DIM_PATTERN, setMdxModelFrames } from './mdxModelPatch';

export {
  ONNX_DTYPE_DOUBLE,
  ONNX_DTYPE_FLOAT,
  ONNX_DTYPE_FLOAT16,
  ONNX_DTYPE_INT32,
  ONNX_DTYPE_INT64,
  computeBatchNormAffine,
  float16BitsToFloat32,
  float32ToFloat16Bits,
  fuseBatchNormIntoConvWeights,
  getTensorFloat32,
  packFloat32ToFloat16Array,
  parseOnnxModel,
} from './onnxGraph';
export type {
  BatchNormAffine,
  OnnxAttributeValue,
  OnnxGraph,
  OnnxNode,
  OnnxTensor,
  OnnxValueInfo,
} from './onnxGraph';

export { buildGpuUnetShaders } from './gpuUnetShaders';
export type { GpuUnetPrecision, GpuUnetShaderSet } from './gpuUnetShaders';

export {
  compileMdxGpuPlan,
  createGpuUnet,
  createGpuUnetFromNavigator,
  packConvWeightVec4,
  packMatMulWeightVec4,
} from './gpuUnet';
export type {
  CompiledMdxPlan,
  CompiledOp,
  GpuUnetAdapterLike,
  GpuUnetBufferLike,
  GpuUnetDeviceLike,
  GpuUnetEngine,
  GpuUnetInitResult,
  NavigatorGpuForUnet,
  TensorShape4D,
} from './gpuUnet';

export {
  DEFAULT_MDX_VOC_FT_URL,
  DEFAULT_MDX_VOC_FT_URLS,
  MDX_CHUNK_SIZE,
  MDX_COMPENSATE,
  MDX_DEFAULT_OVERLAP,
  MDX_DIM_F,
  MDX_DIM_T,
  MDX_HOP_LENGTH,
  MDX_MEDIUM_DIM_T,
  MDX_N_FFT,
  MDX_SAMPLE_RATE,
  MDX_SHORT_DIM_T,
  MDX_TRIM,
  fft7680,
  ifft7680,
  mdxStftForward,
  mdxStftInverse,
  mdxWindowSamples,
  resampleChannelCubic,
  resampleStereo,
  runMdxSegmented,
} from './mdxStft';

export {
  WEBGPU_MDX_STFT_SHADERS,
  createWebGpuMdxStft,
  mdxStftForward15x512Ref,
  mdxStftInverse15x512Ref,
} from './webgpuMdxStft';
export type {
  WebGpuBufferLike,
  WebGpuDeviceLike,
  WebGpuMdxStftEngine,
} from './webgpuMdxStft';

export {
  DEFAULT_ROFORMER_URL,
  ROFORMER_CHUNK_SIZE,
  ROFORMER_DEFAULT_OVERLAP,
  ROFORMER_DIM_F,
  ROFORMER_DIM_T,
  ROFORMER_FEATURES,
  ROFORMER_HOP_LENGTH,
  ROFORMER_MASK_ELEMENTS,
  ROFORMER_MASK_FREQ_STEREO,
  ROFORMER_N_FFT,
  ROFORMER_SAMPLE_RATE,
  ROFORMER_TRIM,
  roformerApplyComplexMaskAndIstft,
  roformerStftForward,
  runRoformerSegmented,
} from './roformerStft';

export { SongOpfsCache, buildCacheKey } from './opfsCache';
export type { CachedSongData, CachedSongSaveInput } from './opfsCache';

export {
  computeLocalAudioSongId,
  decodeLocalAudioFile,
  extractAudioChunkAt,
  getLocalChunkPlan,
  isSupportedLocalAudioFile,
  parseId3Tags,
  sliceStereoBufferToChunks,
} from './localAudioFile';
export type {
  DecodedLocalAudio,
  LocalChunkPlan,
  LocalChunkRange,
  ParsedAudioTags,
  PcmChannelBuffer,
} from './localAudioFile';

export {
  KaraokePlaybackEngine,
  createStereoAudioBuffer,
  setMicrophoneInUse,
} from './playbackEngine';
export type {
  PlaybackMonitorMode,
  StreamingModeOptions,
  TrackAudioBuffers,
  TrackAudioUrls,
} from './playbackEngine';
