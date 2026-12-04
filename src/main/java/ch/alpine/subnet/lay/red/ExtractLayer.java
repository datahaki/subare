// code by jph
package ch.alpine.subnet.lay.red;

import java.io.Serializable;

import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.io.MathematicaFormat;

/** used in attention */
public class ExtractLayer implements NetLayer, Serializable {
  private static final Scalar _0 = RealScalar.of(0.0);
  private final int index;
  private transient Tensor inputCache;

  public ExtractLayer(int index) {
    this.index = index;
  }

  @Override
  public Tensor forward(Tensor x) {
    return (inputCache = x).get(index);
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    return (inputCache = X).get(Tensor.ALL, index);
  }

  @Override
  public Tensor back(Tensor gradOutput) {
    Tensor gradIn = Array.same(_0, Dimensions.of(inputCache));
    gradIn.set(gradOutput, index);
    return gradIn;
  }

  @Override
  public Tensor backBatch(Tensor gradOutput) {
    Tensor gradIn = Array.same(_0, Dimensions.of(inputCache));
    gradIn.set(gradOutput, Tensor.ALL, index);
    return gradIn;
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("ExtractLayer", index);
  }
}
