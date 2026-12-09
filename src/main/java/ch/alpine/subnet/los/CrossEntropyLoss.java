// code by jph, gemini
package ch.alpine.subnet.los;

import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.io.MathematicaFormat;

public enum CrossEntropyLoss {
  ;
  public static final LossFunction SCALAR = new AverageLossFunction() {
    /** @param probabilities = SoftmaxVector.of(logits)
     * @param target is a scalar of integer value between 0, 1, 2, and "number of classes"
     * @return */
    @Override
    public NetLoss compute(Tensor probabilities, Tensor target) {
      int k = Scalars.intValueExact((Scalar) target);
      Scalar loss = SafeLog.FUNCTION.apply(probabilities.Get(k)).negate();
      Tensor gradOutput = probabilities.copy();
      gradOutput.set(RealScalar.ONE.negate()::add, k);
      return new NetLoss(loss, gradOutput);
    }

    @Override
    public String toString() {
      return MathematicaFormat.concise("CrossEntropyLoss");
    }
  };
}
