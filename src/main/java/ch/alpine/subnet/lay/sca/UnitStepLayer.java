// code by jph
package ch.alpine.subnet.lay.sca;

import java.io.Serializable;

import ch.alpine.subnet.lay.SpecialTerminalLayer;
import ch.alpine.subnet.los.AbstractBinaryCrossEntropy;
import ch.alpine.subnet.los.LossFunction;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.sca.UnitStep;

/** for binary classification */
public class UnitStepLayer implements SpecialTerminalLayer, Serializable {
  private transient Tensor logits;

  /** @param x required to be a scalar
   * @return integer scalar 0 or 1 */
  @Override
  public Tensor forward(Tensor x) {
    return (logits = x).maps(UnitStep.FUNCTION);
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    return (logits = X).maps(UnitStep.FUNCTION);
  }

  @Override
  public LossFunction lossFunction() {
    return new AbstractBinaryCrossEntropy() {
      @Override
      protected Tensor logits() {
        return logits;
      }
    };
  }

  @Override
  public Tensor back(Tensor gradOutput) {
    return gradOutput;
  }

  @Override
  public Tensor backBatch(Tensor gradOutput) {
    return gradOutput;
  }

  @Override
  public String toString() {
    return "UnitStepLayer";
  }
}
