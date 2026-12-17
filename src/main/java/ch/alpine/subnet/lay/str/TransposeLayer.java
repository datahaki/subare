// code by jph
package ch.alpine.subnet.lay.str;

import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.alg.Transpose;
import ch.alpine.tensor.io.MathematicaFormat;

/** <p>inspired by
 * <a href="https://reference.wolfram.com/language/ref/TransposeLayer.html">TransposeLayer</a> */
public enum TransposeLayer implements NetLayer {
  INSTANCE;

  @Override
  public Tensor forward(Tensor x) {
    return Transpose.of(x);
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    return TensorMap.of(Transpose::of, X);
  }

  @Override
  public Tensor back(Tensor gradOutput) {
    return Transpose.of(gradOutput);
  }

  @Override
  public Tensor backBatch(Tensor gradOutput) {
    return TensorMap.of(Transpose::of, gradOutput);
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("TransposeLayer");
  }
}
