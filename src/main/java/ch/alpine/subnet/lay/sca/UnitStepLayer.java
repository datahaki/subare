// code by jph
package ch.alpine.subnet.lay.sca;

import java.io.Serializable;

import ch.alpine.subnet.lay.SpecialTerminalLayer;
import ch.alpine.subnet.los.BinaryCrossEntropy;
import ch.alpine.subnet.los.LossFunction;
import ch.alpine.subnet.los.ModifiedPredictionLoss;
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
    return new ModifiedPredictionLoss(BinaryCrossEntropy.INSTANCE) {
      @Override
      protected Tensor prediction() {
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
