// code by jph
package ch.alpine.subnet.lay.emb;

import java.io.Serializable;

import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.ConstantArray;
import ch.alpine.tensor.io.MathematicaFormat;
import ch.alpine.tensor.mat.IdentityMatrix;
import ch.alpine.tensor.sca.N;

/** Embeds an integer between 0 and (v-1) as a unit vector
 * 
 * inspired by
 * <a href="https://reference.wolfram.com/language/ref/UnitVectorLayer.html">UnitVectorLayer</a> */
public class UnitVectorLayer implements NetLayer, Serializable {
  private final Tensor[] id;

  /** @param v vocabulary size */
  public UnitVectorLayer(int v) {
    id = IdentityMatrix.stream(v) //
        .map(row -> row.maps(N.DOUBLE)) //
        .map(Tensor::unmodifiable) //
        .toArray(Tensor[]::new);
  }

  private Tensor pointwise(Scalar s) {
    return id[Scalars.intValueExact(s)];
  }

  @Override
  public Tensor forward(Tensor x) {
    return x.maps(this::pointwise);
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    return X.maps(this::pointwise);
  }

  @Override
  public Tensor back(Tensor gradOutput) {
    return Tensors.unmodifiableEmpty();
  }

  @Override
  public Tensor backBatch(Tensor gradOutput) {
    return ConstantArray.of(Tensors.empty(), gradOutput.length());
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("UnitVectorLayer", id.length);
  }
}
