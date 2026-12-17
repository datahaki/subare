// code by gemini
package ch.alpine.subnet.los;

import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Numel;
import ch.alpine.tensor.ext.Integers;
import ch.alpine.tensor.io.MathematicaFormat;
import ch.alpine.tensor.sca.exp.LogisticSigmoid;

public final class BinaryCrossEntropy extends AverageLossFunction {
  /** works on general tensors */
  public static final LossFunction INSTANCE = new BinaryCrossEntropy();
  /** implementation is specialized for Scalar output */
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
      return MathematicaFormat.concise("BinaryCrossEntropy[SCALAR]");
    }
  };

  private BinaryCrossEntropy() {
  }

  private static NetLoss raw(Tensor logits, Tensor target) {
    if (logits instanceof Scalar z && target instanceof Scalar y)
      return new NetLoss( //
          BceFromLogit.FUNCTION.apply(z, y), //
          LogisticSigmoid.FUNCTION.apply(z).subtract(y));
    int length = Integers.requireEquals(logits.length(), target.length());
    Scalar lossSum = RealScalar.ZERO;
    Tensor grad = Tensors.reserve(length);
    for (int i = 0; i < length; ++i) {
      NetLoss sub = raw(logits.get(i), target.get(i));
      lossSum = lossSum.add(sub.loss());
      grad.append(sub.gradOutput());
    }
    return new NetLoss(lossSum, grad);
  }

  @Override
  public NetLoss compute(Tensor logits, Tensor target) {
    int count = Numel.of(logits);
    Scalar invCount = Rational.of(1, count);
    NetLoss total = raw(logits, target);
    return new NetLoss( //
        total.loss().multiply(invCount), //
        total.gradOutput().multiply(invCount));
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("BinaryCrossEntropy");
  }
}
