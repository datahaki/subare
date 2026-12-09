// code by gemini
package ch.alpine.subnet.los;

import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.io.MathematicaFormat;
import ch.alpine.tensor.sca.exp.LogisticSigmoid;

/** implementation is specialized for Scalar output */
public enum BinaryCrossEntropy {
  ;
  public static final LossFunction SCALAR = new AverageLossFunction() {
    /** @param logits raw logit Scalar
     * @param target scalar (0 or 1, or soft label in [0, 1])
     * @return loss and gradient */
    @Override
    public NetLoss compute(Tensor logits, Tensor target) {
      Scalar z = (Scalar) logits;
      Scalar y = (Scalar) target;
      return new NetLoss( //
          BceFromLogit.FUNCTION.apply(z, y), //
          LogisticSigmoid.FUNCTION.apply(z).subtract(y));
    }

    @Override
    public final String toString() {
      return MathematicaFormat.concise("BinaryCrossEntropy");
    }
  };
}
