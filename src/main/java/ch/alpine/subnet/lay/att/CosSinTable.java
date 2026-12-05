// code by gemini, jph
package ch.alpine.subnet.lay.att;

import java.io.Serializable;
import java.util.function.Function;

import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.lie.rot.AngleVector;
import ch.alpine.tensor.sca.pow.Power;

public record CosSinTable(int d_k, double base) implements Function<Integer, Tensor>, Serializable {
  @Override
  public Tensor apply(Integer tLen) {
    int half = d_k / 2;
    Scalar baseScalar = RealScalar.of(base);
    Tensor invFreqs = Tensors.reserve(half);
    for (int m = 0; m < half; ++m) {
      Scalar exponent = RealScalar.of((-2.0 * m) / d_k);
      invFreqs.append(Power.of(baseScalar, exponent));
    }
    Tensor table = Tensors.reserve(tLen);
    for (int pos = 0; pos < tLen; ++pos) {
      Scalar posScalar = RealScalar.of(pos);
      Tensor row = Tensors.reserve(half);
      for (int m = 0; m < half; ++m)
        row.append(AngleVector.of(posScalar.multiply(invFreqs.Get(m))));
      table.append(row);
    }
    return table;
  }
}
