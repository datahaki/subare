// code by jph
package ch.alpine.subnet.los;

import java.util.stream.IntStream;

import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.ext.Integers;
import ch.alpine.tensor.sca.Sign;
import ch.alpine.tensor.sca.exp.Log;

public enum SoftTargetLoss {
  ;
  /** used for soft targets */
  public static final LossFunction VECTOR = new AverageLossFunction() {
    @Override
    public NetLoss compute(Tensor probabilities, Tensor target) {
      int length = Integers.requireEquals(probabilities.length(), target.length());
      // TODO simplify to: target.dot( probabilities.maps(CrossEntropyLoss::safeLog)).negate() (!);
      Scalar dot = IntStream.range(0, length) //
          .mapToObj(i -> Sign.requirePositiveOrZero(target.Get(i)) //
              .multiply(SafeLog.FUNCTION.apply(probabilities.Get(i)))) //
          .reduce(Scalar::add) //
          .orElse(RealScalar.ZERO);
      return new NetLoss(dot.negate(), probabilities.subtract(target));
    }

    @Override
    public String toString() {
      return "SoftTargetLoss";
    }
  };
  public static final LossFunction KL_DIVERGENCE = new AverageLossFunction() {
    @Override
    public NetLoss compute(Tensor probabilities, Tensor target) {
      int length = Integers.requireEquals(probabilities.length(), target.length());
      Scalar divergence = IntStream.range(0, length) //
          .mapToObj(i -> Sign.requirePositiveOrZero(target.Get(i))) //
          .filter(Scalars::nonZero) //
          .map(t -> t.multiply(Log.FUNCTION.apply(t) //
              .subtract(SafeLog.FUNCTION.apply(probabilities.Get(IntStream.range(0, length) //
                  .filter(idx -> target.Get(idx) == t) //
                  .findFirst() //
                  .orElseThrow()))))) //
          .reduce(RealScalar.ZERO, Scalar::add);
      return new NetLoss(divergence, probabilities.subtract(target));
    }

    @Override
    public String toString() {
      return "KLDivergenceLoss";
    }
  };
}
