// code by gemini
// adapted by jph
package ch.alpine.subnet.awi;

import java.io.Serializable;

import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.TensorZip;
import ch.alpine.tensor.alg.ConstantArray;
import ch.alpine.tensor.ext.Integers;
import ch.alpine.tensor.io.MathematicaFormat;
import ch.alpine.tensor.red.Mean;

/** Global 1D average pooling layer without trainable parameters. */
public class GlobalAveragePooling1D implements NetLayer, Serializable {
  public static GlobalAveragePooling1D of() {
    return new GlobalAveragePooling1D();
  }

  private transient Tensor inputCache;

  protected GlobalAveragePooling1D() {
  }

  @Override // from NetLayer
  public Tensor forward(Tensor x) {
    return Mean.of(inputCache = x);
  }

  @Override // from NetLayer
  public Tensor forwardBatch(Tensor X) {
    return TensorMap.of(Mean::of, inputCache = X);
  }

  /** if x is tensor -> gradOut is with one less rank than x
   * in particular: if x is vector -> gradout is scalar
   * 
   * @param x
   * @param gradOutput
   * @return */
  private Tensor backSingle(Tensor x, Tensor gradOutput) {
    int length = Integers.requirePositive(x.length());
    return ConstantArray.of(gradOutput.multiply(RealScalar.of(1.0 / length)), length);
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
    return MathematicaFormat.concise("GlobalAveragePooling1D");
  }
}
