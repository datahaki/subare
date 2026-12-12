// code by gemini
// adapted by jph
package ch.alpine.subnet.awi;

import java.io.Serializable;
import java.util.List;
import java.util.OptionalInt;

import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.tensor.DoubleScalar;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.Join;
import ch.alpine.tensor.ext.ArgMax;
import ch.alpine.tensor.ext.Integers;
import ch.alpine.tensor.io.MathematicaFormat;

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
  private transient Tensor argmaxCache;
  private transient Tensor batchArgmaxCache;
  transient Tensor outputCache;

  protected MaxPooling1D(int poolSize, int stride, int padding) {
    this.poolSize = Integers.requirePositive(poolSize);
    this.stride = Integers.requirePositive(stride);
    this.padding = Integers.requirePositiveOrZero(padding);
  }

  private static OptionalInt channelCount(Tensor x) {
    return x.ref(0) instanceof Scalar //
        ? OptionalInt.empty()
        : OptionalInt.of(x.ref(0).length());
  }

  private Tensor pad(Tensor x, OptionalInt channels) {
    if (padding == 0) {
      return x;
    }
    List<Integer> padShape = channels.isPresent() //
        ? List.of(padding, channels.getAsInt())
        : List.of(padding);
    Tensor edge = Array.same(DoubleScalar.NEGATIVE_INFINITY, padShape);
    return Join.of(edge, x, edge);
  }

  private Tensor unpad(Tensor gradPadded, int rawLength) {
    return padding == 0 ? gradPadded : gradPadded.extract(padding, padding + rawLength);
  }

  private int windowArgMaxIndex(Tensor xp, OptionalInt channel, int start) {
    Iterable<Tensor> window = channel.isPresent() //
        ? Tensors.vector(i -> xp.Get(start + i, channel.getAsInt()), poolSize)
        : xp.extract(start, start + poolSize);
    int relIdx = ArgMax.of(window);
    return start + Integers.requirePositiveOrZero(relIdx);
  }

  private Tensor forwardSingle(Tensor x) {
    OptionalInt channels = channelCount(x);
    Tensor xp = pad(x, channels);
    int outLen = Integers.requirePositive((xp.length() - poolSize) / stride + 1);
    if (channels.isEmpty()) {
      Tensor indices = Tensors.reserve(outLen);
      Tensor out = Tensors.vector(t -> {
        int idx = windowArgMaxIndex(xp, OptionalInt.empty(), t * stride);
        indices.append(RealScalar.of(idx));
        return xp.Get(idx);
      }, outLen);
      argmaxCache = indices;
      return out;
    }
    int cCount = channels.getAsInt();
    Tensor indices = Tensors.reserve(outLen);
    Tensor out = Tensors.vector(t -> {
      int start = t * stride;
      Tensor rowOut = Tensors.reserve(cCount);
      Tensor rowIdx = Tensors.reserve(cCount);
      for (int c = 0; c < cCount; c++) {
        int idx = windowArgMaxIndex(xp, OptionalInt.of(c), start);
        rowIdx.append(RealScalar.of(idx));
        rowOut.append(xp.Get(idx, c));
      }
      indices.append(rowIdx);
      return rowOut;
    }, outLen);
    argmaxCache = indices;
    return out;
  }

  private Tensor backWithIndices(Tensor x, Tensor gradOutput, Tensor indices) {
    OptionalInt channels = channelCount(x);
    int paddedLen = x.length() + 2 * padding;
    int outLen = gradOutput.length();
    if (channels.isEmpty()) {
      Tensor gradPadded = Array.same(_0, paddedLen);
      for (int t = 0; t < outLen; t++) {
        int target = Scalars.intValueExact(indices.Get(t));
        gradPadded.set(gradPadded.Get(target).add(gradOutput.Get(t)), target);
      }
      return unpad(gradPadded, x.length());
    }
    int cCount = channels.getAsInt();
    Tensor gradPadded = Array.same(_0, paddedLen, cCount);
    for (int t = 0; t < outLen; t++) {
      for (int c = 0; c < cCount; c++) {
        int target = Scalars.intValueExact(indices.Get(t, c));
        gradPadded.set(gradPadded.Get(target, c).add(gradOutput.Get(t, c)), target, c);
      }
    }
    return unpad(gradPadded, x.length());
  }

  @Override // from NetLayer
  public Tensor forward(Tensor x) {
    return outputCache = forwardSingle(inputCache = x);
  }

  @Override // from NetLayer
  public Tensor forwardBatch(Tensor X) {
    inputCache = X;
    int batchSize = X.length();
    Tensor perSampleIndices = Tensors.reserve(batchSize);
    Tensor out = Tensors.reserve(batchSize);
    for (int b = 0; b < batchSize; b++) {
      out.append(forwardSingle(X.get(b)));
      perSampleIndices.append(argmaxCache);
    }
    batchArgmaxCache = perSampleIndices;
    return outputCache = out;
  }

  @Override // from NetLayer
  public Tensor back(Tensor gradOutput) {
    return backWithIndices(inputCache, gradOutput, argmaxCache);
  }

  @Override // from NetLayer
  public Tensor backBatch(Tensor gradOutput) {
    int batchSize = inputCache.length();
    Tensor result = Tensors.reserve(batchSize);
    for (int b = 0; b < batchSize; b++) {
      result.append(backWithIndices(inputCache.get(b), gradOutput.get(b), batchArgmaxCache.get(b)));
    }
    return result;
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("MaxPooling1D", poolSize, stride, padding);
  }
}
