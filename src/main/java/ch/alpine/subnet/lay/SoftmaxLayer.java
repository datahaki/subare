// code by jph
package ch.alpine.subnet.lay;

import java.io.Serializable;

import ch.alpine.subnet.los.AbstractCrossEntropyLoss;
import ch.alpine.subnet.los.CrossEntropyLoss;
import ch.alpine.subnet.los.LossFunction;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.nrm.SoftmaxVector;

/** inspired by
 * <a href="https://reference.wolfram.com/language/ref/SoftmaxLayer.html">SoftmaxLayer</a> */
public class SoftmaxLayer implements SpecialTerminalLayer, NetLayer, Serializable {
  private transient Tensor probabilities;

  @Override
  public Tensor forward(Tensor logits) {
    return probabilities = SoftmaxVector.of(logits);
  }

  @Override
  public Tensor forwardBatch(Tensor logits) {
    return TensorMap.of(SoftmaxVector::of, logits);
  }

  @Override
  public LossFunction lossFunction() {
    return new AbstractCrossEntropyLoss(CrossEntropyLoss.VECTOR) {
      @Override
      protected Tensor probabilities() {
        return probabilities;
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
    return "SoftmaxLayer";
  }
}
