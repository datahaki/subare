// code by gemini
// adapted by jph
package ch.alpine.subnet.awi;

import java.io.Serializable;
import java.util.List;
import java.util.OptionalInt;

import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.TensorZip;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.Join;
import ch.alpine.tensor.ext.Integers;
import ch.alpine.tensor.io.MathematicaFormat;

/** 1D average pooling layer without trainable parameters. */
public class AveragePooling1D implements NetLayer, Serializable {
  private static final Scalar _0 = RealScalar.of(0.0);

  public static AveragePooling1D of(int poolSize) {
    return of(poolSize, poolSize, 0);
  }

  public static AveragePooling1D of(int poolSize, int stride) {
    return of(poolSize, stride, 0);
  }

  public static AveragePooling1D of(int poolSize, int stride, int padding) {
    return new AveragePooling1D(poolSize, stride, padding);
  }

  private final int poolSize;
  private final int stride;
  private final int padding;
  private final Scalar invPoolSize;
  private transient Tensor inputCache;
  transient Tensor outputCache;

  protected AveragePooling1D(int poolSize, int stride, int padding) {
    this.poolSize = Integers.requirePositive(poolSize);
    this.stride = Integers.requirePositive(stride);
    this.padding = Integers.requirePositiveOrZero(padding);
    invPoolSize = Rational.of(1, this.poolSize);
  }

  private OptionalInt channelCount(Tensor x) {
    return x.get(0) instanceof Scalar //
        ? OptionalInt.empty()
        : OptionalInt.of(x.get(0).length());
  }

  private Tensor pad(Tensor x, OptionalInt channels) {
    if (padding == 0) {
      return x;
    }
    List<Integer> padShape = channels.isPresent() //
        ? List.of(padding, channels.getAsInt())
        : List.of(padding);
    Tensor edge = Array.same(_0, padShape);
    return Join.of(edge, x, edge);
  }

  private Tensor unpad(Tensor gradPadded, int rawLength) {
    return padding == 0 ? gradPadded : gradPadded.extract(padding, padding + rawLength);
  }

  private Scalar windowAverage1D(Tensor xp, int start) {
    Scalar sum = invPoolSize.zero();
    for (int i = 0; i < poolSize; i++) {
      sum = sum.add(xp.Get(start + i));
    }
    return sum.multiply(invPoolSize);
  }

  private Tensor windowAverageChannels(Tensor xp, int start, int cCount) {
    Tensor row = Tensors.reserve(cCount);
    for (int c = 0; c < cCount; c++) {
      Scalar sum = invPoolSize.zero();
      for (int i = 0; i < poolSize; i++) {
        sum = sum.add(xp.Get(start + i, c));
      }
      row.append(sum.multiply(invPoolSize));
    }
    return row;
  }

  private Tensor forwardSingle(Tensor x) {
    OptionalInt channels = channelCount(x);
    Tensor xp = pad(x, channels);
    int outLen = Integers.requirePositive((xp.length() - poolSize) / stride + 1);
    if (channels.isEmpty()) {
      return Tensors.vector(t -> windowAverage1D(xp, t * stride), outLen);
    }
    int cCount = channels.getAsInt();
    return Tensors.vector(t -> windowAverageChannels(xp, t * stride, cCount), outLen);
  }

  private Tensor backSingle(Tensor x, Tensor gradOutput) {
    OptionalInt channels = channelCount(x);
    int paddedLen = x.length() + 2 * padding;
    int outLen = gradOutput.length();
    if (channels.isEmpty()) {
      Tensor gradPadded = Array.same(_0, paddedLen);
      for (int t = 0; t < outLen; t++) {
        Scalar share = gradOutput.Get(t).multiply(invPoolSize);
        int start = t * stride;
        for (int i = 0; i < poolSize; i++) {
          int idx = start + i;
          gradPadded.set(gradPadded.Get(idx).add(share), idx);
        }
      }
      return unpad(gradPadded, x.length());
    }
    int cCount = channels.getAsInt();
    Tensor gradPadded = Array.same(_0, paddedLen, cCount);
    for (int t = 0; t < outLen; t++) {
      int start = t * stride;
      for (int c = 0; c < cCount; c++) {
        Scalar share = gradOutput.Get(t, c).multiply(invPoolSize);
        for (int i = 0; i < poolSize; i++) {
          int idx = start + i;
          gradPadded.set(gradPadded.Get(idx, c).add(share), idx, c);
        }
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
    return outputCache = TensorMap.of(this::forwardSingle, inputCache = X);
  }

  @Override // from NetLayer
  public Tensor back(Tensor gradOutput) {
    return backSingle(inputCache, gradOutput);
  }

  @Override // from NetLayer
  public Tensor backBatch(Tensor gradOutput) {
    return TensorZip.of(this::backSingle, inputCache, gradOutput);
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("AveragePooling1D", poolSize, stride, padding);
  }
}
