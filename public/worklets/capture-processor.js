/**
 * AudioWorkletProcessor that captures stereo PCM from a shared browser tab
 * (via `MediaStreamAudioSourceNode`) into fixed-size frame blocks and transfers
 * them to the main thread via `MessagePort` with zero per-quantum allocations.
 *
 * Why block batching matters:
 * Web Audio invokes `process()` every 128 samples (~2.9 ms at 44.1 kHz).
 * Posting every quantum would flood the main thread (~345 messages/sec).
 * Accumulating into 4096-sample blocks (~93 ms) cuts IPC overhead by 32x while
 * keeping rolling-capture latency negligible compared to the 8-second window.
 */

const DEFAULT_BLOCK_SIZE = 4096;

class TabCaptureProcessor extends AudioWorkletProcessor {
  /**
   * @param {AudioWorkletNodeOptions} [options]
   */
  constructor(options) {
    super();
    const configured = options?.processorOptions?.blockSize;
    this.blockSize = typeof configured === 'number' && configured >= 128 ? configured : DEFAULT_BLOCK_SIZE;
    this.leftBuffer = new Float32Array(this.blockSize);
    this.rightBuffer = new Float32Array(this.blockSize);
    this.writeOffset = 0;
    this.active = true;

    this.port.onmessage = (event) => {
      if (event.data && event.data.type === 'stop') {
        this.flushPartialBlock();
        this.active = false;
      }
    };
  }

  /**
   * Transfer the completed stereo block to the main thread and allocate fresh buffers.
   */
  flushFullBlock() {
    const left = this.leftBuffer;
    const right = this.rightBuffer;
    this.leftBuffer = new Float32Array(this.blockSize);
    this.rightBuffer = new Float32Array(this.blockSize);
    this.writeOffset = 0;

    this.port.postMessage(
      { type: 'pcm', left, right, sampleRate },
      [left.buffer, right.buffer]
    );
  }

  /**
   * Flush any remaining samples when capture stops so the song tail isn't truncated.
   */
  flushPartialBlock() {
    if (this.writeOffset <= 0) {
      return;
    }
    const left = this.leftBuffer.slice(0, this.writeOffset);
    const right = this.rightBuffer.slice(0, this.writeOffset);
    this.writeOffset = 0;

    this.port.postMessage(
      { type: 'pcm', left, right, sampleRate },
      [left.buffer, right.buffer]
    );
  }

  /**
   * @param {Float32Array[][]} inputs
   * @returns {boolean}
   */
  process(inputs) {
    if (!this.active) {
      return false;
    }

    const input = inputs[0];
    if (!input || input.length === 0) {
      return true;
    }

    const srcLeft = input[0];
    if (!srcLeft || srcLeft.length === 0) {
      return true;
    }
    // Mirror mono streams into stereo so downstream separation always receives 2 channels.
    const srcRight = input.length > 1 && input[1] ? input[1] : srcLeft;

    let readIndex = 0;
    while (readIndex < srcLeft.length) {
      const spaceRemaining = this.blockSize - this.writeOffset;
      const copyCount = Math.min(spaceRemaining, srcLeft.length - readIndex);

      this.leftBuffer.set(srcLeft.subarray(readIndex, readIndex + copyCount), this.writeOffset);
      this.rightBuffer.set(srcRight.subarray(readIndex, readIndex + copyCount), this.writeOffset);

      this.writeOffset += copyCount;
      readIndex += copyCount;

      if (this.writeOffset >= this.blockSize) {
        this.flushFullBlock();
      }
    }

    return true;
  }
}

registerProcessor('tab-capture-processor', TabCaptureProcessor);
