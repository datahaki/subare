// code by jph, gemini
package ch.alpine.subnet.los;

import java.io.Serializable;
import java.util.stream.IntStream;

import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.api.ScalarUnaryOperator;
import ch.alpine.tensor.ext.Integers;
import ch.alpine.tensor.io.MathematicaFormat;
import ch.alpine.tensor.red.Max;
import ch.alpine.tensor.sca.Sign;
import ch.alpine.tensor.sca.exp.Log;

public enum CrossEntropyLoss implements LossFunction, Serializable {
  SCALAR {
    /** @param probabilities = SoftmaxVector.of(logits)
     * @param target is a scalar of integer value between 0, 1, 2, and "number of classes"
     * @return */
    @Override
    public NetLoss compute(Tensor probabilities, Tensor target) {
      int k = Scalars.intValueExact((Scalar) target);
      Scalar loss = safeLog(probabilities.Get(k)).negate();
      Tensor gradOutput = probabilities.copy();
      gradOutput.set(RealScalar.ONE.negate()::add, k);
      return new NetLoss(loss, gradOutput);
    }
  },
  /** used for soft targets */
  VECTOR {
    @Override
    public NetLoss compute(Tensor probabilities, Tensor target) {
      int length = Integers.requireEquals(probabilities.length(), target.length());
      // TODO simplify to: target.dot( probabilities.maps(CrossEntropyLoss::safeLog)).negate() (!);
      Scalar dot = IntStream.range(0, length) //
          .mapToObj(i -> Sign.requirePositiveOrZero(target.Get(i)) //
              .multiply(safeLog(probabilities.Get(i)))) //
          .reduce(Scalar::add) //
          .orElse(RealScalar.ZERO);
      return new NetLoss(dot.negate(), probabilities.subtract(target));
    }
  },
  KL_DIVERGENCE {
    @Override
    public NetLoss compute(Tensor probabilities, Tensor target) {
      int length = Integers.requireEquals(probabilities.length(), target.length());
      Scalar divergence = IntStream.range(0, length) //
          .mapToObj(i -> Sign.requirePositiveOrZero(target.Get(i))) //
          .filter(Scalars::nonZero) //
          .map(t -> t.multiply(Log.FUNCTION.apply(t) //
              .subtract(safeLog(probabilities.Get(IntStream.range(0, length) //
                  .filter(idx -> target.Get(idx) == t) //
                  .findFirst() //
                  .orElseThrow()))))) //
          .reduce(RealScalar.ZERO, Scalar::add);
      return new NetLoss(divergence, probabilities.subtract(target));
    }
  };

  /** @param _p is discarded, probabilities() will be queried instead
   * @param target vector of integers
   * @return */
  @Override
  public final NetLoss computeBatch(Tensor prediction, Tensor target) {
    return StaticHelper.computeBatch(this, prediction, target);
  }

  private static final ScalarUnaryOperator MAX = Max.function(RealScalar.of(1e-15));

  private static Scalar safeLog(Scalar value) {
    return Log.FUNCTION.apply(MAX.apply(Sign.requirePositiveOrZero(value)));
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("CrossEntropyLoss", name());
  }
}
