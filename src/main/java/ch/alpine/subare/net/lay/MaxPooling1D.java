// code by gemini
// adapted by jph
package ch.alpine.subare.net.lay;

import java.io.Serializable;
import java.util.List;
import java.util.OptionalInt;

import ch.alpine.tensor.DoubleScalar;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Slash;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.Join;
import ch.alpine.tensor.ext.Integers;
import ch.alpine.tensor.io.MathematicaFormat;

/** 1D max pooling layer without trainable parameters. */
public class MaxPooling1D implements NetLayer, Serializable {
  private static final Scalar _0 = RealScalar.of(0.0);

  public static MaxPooling1D of(int poolSize) {
    return of(poolSize, poolSize, 0);
  }

  public static MaxPooling1D of(int poolSize, int stride) {
    return of(poolSize, stride, 0);
  }

  public static MaxPooling1D of(int poolSize, int stride, int padding) {
    return new MaxPooling1D(poolSize, stride, padding);
  }

  private final int poolSize;
  private final int stride;
  private final int padding;
  private transient Tensor inputCache;
  private transient int[][] argmaxCache;

  public MaxPooling1D(int poolSize, int stride, int padding) {
    this.poolSize = Integers.requirePositive(poolSize);
    this.stride = Integers.requirePositive(stride);
    this.padding = Integers.requirePositiveOrZero(padding);
  }

  private static OptionalInt channelCount(Tensor x) {
    return x.get(0) instanceof Scalar //
        ? OptionalInt.empty()
        : OptionalInt.of(x.get(0).length());
  }

  private Tensor pad(Tensor x, OptionalInt channels, Scalar padValue) {
    if (padding == 0) {
      return x;
    }
    List<Integer> padShape = channels.isPresent() //
        ? List.of(padding, channels.getAsInt())
        : List.of(padding);
    Tensor edge = Array.same(padValue, padShape);
    return Join.of(edge, x, edge);
  }

  private int argmaxWindow(Tensor xp, OptionalInt channel, int start) {
    // return start + ArgMax.of(xp.block(List.of(start), List.of(poolSize)));
    int bestIdx = start;
    Scalar best = channel.isPresent() //
        ? xp.Get(start, channel.getAsInt())
        : xp.Get(start);
    for (int i = 1; i < poolSize; i++) {
      int idx = start + i;
      Scalar cand = channel.isPresent() //
          ? xp.Get(idx, channel.getAsInt())
          : xp.Get(idx);
      if (Scalars.lessThan(best, cand)) {
        best = cand;
        bestIdx = idx;
      }
    }
    return bestIdx;
  }

  private Tensor forwardSingle(Tensor x) {
    OptionalInt channels = channelCount(x);
    Tensor xp = pad(x, channels, DoubleScalar.NEGATIVE_INFINITY);
    int outLen = Integers.requirePositive((xp.length() - poolSize) / stride + 1);
    if (channels.isEmpty()) {
      int[] indices = new int[outLen];
      Tensor out = Tensors.vector(t -> {
        int idx = argmaxWindow(xp, OptionalInt.empty(), t * stride);
        indices[t] = idx;
        return xp.Get(idx);
      }, outLen);
      argmaxCache = new int[][] { indices };
      return out;
    }
    int cCount = channels.getAsInt();
    int[][] batchIndices = new int[outLen][cCount];
    Tensor out = Tensors.vector(t -> {
      int start = t * stride;
      Tensor row = Tensors.reserve(cCount);
      for (int c = 0; c < cCount; c++) {
        int idx = argmaxWindow(xp, OptionalInt.of(c), start);
        batchIndices[t][c] = idx;
        row.append(xp.Get(idx, c));
      }
      return row;
    }, outLen);
    argmaxCache = batchIndices;
    return out;
  }

  private Tensor backSingle(Tensor x, Tensor gradOutput) {
    OptionalInt channels = channelCount(x);
    int paddedLen = x.length() + 2 * padding;
    int outLen = gradOutput.length();
    if (channels.isEmpty()) {
      int[] indices = argmaxCache[0];
      Tensor gradPadded = Array.same(_0, paddedLen);
      for (int t = 0; t < outLen; t++) {
        final int target = indices[t];
        final int _t = t;
        gradPadded.set(g -> g.add(gradOutput.Get(_t)), target);
      }
      return padding == 0 ? gradPadded : gradPadded.extract(padding, padding + x.length());
    }
    int cCount = channels.getAsInt();
    Tensor gradPadded = Array.same(_0, paddedLen, cCount);
    for (int t = 0; t < outLen; t++) {
      final int _t = t;
      for (int c = 0; c < cCount; c++) {
        final int _c = c;
        final int target = argmaxCache[t][c];
        gradPadded.set(g -> g.add(gradOutput.Get(_t, _c)), target, c);
      }
    }
    return padding == 0 ? gradPadded : gradPadded.extract(padding, padding + x.length());
  }

  @Override // from NetLayer
  public Tensor forward(Tensor x) {
    return forwardSingle(inputCache = x);
  }

  @Override // from NetLayer
  public Tensor forwardBatch(Tensor X) {
    return Slash.of(inputCache = X, this::forwardSingle);
  }

  @Override // from NetLayer
  public Tensor back(Tensor gradOutput) {
    return backSingle(inputCache, gradOutput);
  }

  @Override // from NetLayer
  public Tensor backBatch(Tensor gradOutput) {
    return Slash.of(this::backSingle, inputCache, gradOutput);
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("MaxPooling1D", poolSize, stride, padding);
  }
}
