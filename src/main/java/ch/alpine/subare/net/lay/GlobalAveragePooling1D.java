// code by gemini
// adapted by jph
package ch.alpine.subare.net.lay;

import java.io.Serializable;

import ch.alpine.tensor.Rational;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Slash;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.ext.Integers;
import ch.alpine.tensor.io.MathematicaFormat;

/** Global 1D average pooling layer without trainable parameters. */
public class GlobalAveragePooling1D implements NetLayer, Serializable {
  public static GlobalAveragePooling1D of() {
    return new GlobalAveragePooling1D();
  }

  private transient Tensor inputCache;
  transient Tensor outputCache;

  protected GlobalAveragePooling1D() {
  }

  private Tensor forwardSingle(Tensor x) {
    int length = Integers.requirePositive(x.length());
    Scalar invLength = Rational.of(1, length);
    if (x.get(0) instanceof Scalar) {
      Scalar sum = invLength.zero();
      for (int t = 0; t < length; t++) {
        sum = sum.add(x.Get(t));
      }
      return sum.multiply(invLength);
    }
    int channels = x.get(0).length();
    Tensor sums = Array.same(invLength.zero(), channels);
    for (int t = 0; t < length; t++) {
      sums = sums.add(x.get(t));
    }
    return sums.multiply(invLength);
  }

  private Tensor backSingle(Tensor x, Tensor gradOutput) {
    int length = Integers.requirePositive(x.length());
    Scalar invLength = Rational.of(1, length);
    if (x.get(0) instanceof Scalar) {
      Scalar share = ((Scalar) gradOutput).multiply(invLength);
      return Tensors.vector(_ -> share, length);
    }
    Tensor share = gradOutput.multiply(invLength);
    return Tensors.vector(_ -> share.copy(), length);
  }

  @Override // from NetLayer
  public Tensor forward(Tensor x) {
    return outputCache = forwardSingle(inputCache = x);
  }

  @Override // from NetLayer
  public Tensor forwardBatch(Tensor X) {
    return outputCache = Slash.of(inputCache = X, this::forwardSingle);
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
    return MathematicaFormat.concise("GlobalAveragePooling1D");
  }
}
