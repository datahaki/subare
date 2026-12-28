// code by jph
package ch.alpine.subare.pol;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.val.QsaInterface;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.d.CategoricalDistribution;

/** a policy is a function that maps a state-action pair to a real number,
 * i.e. the probability that a given action is taken when in given state.
 * 
 * <p>The domain is identical to that of a {@link QsaInterface}
 * 
 * <p>Since a PolicyInterface outputs probabilities, the additional constraint holds:
 * sum_a pi(a|s) == 1 for all states s */
public interface Policy {
  DiscreteModel discreteModel();

  /** Hint: for bulk calls use {@link #getDistribution(Tensor)} because
   * function {@link #probability(Tensor, Tensor)} may not scale.
   * 
   * @param state
   * @param action
   * @return probability that action is taken when in given state,
   * the probability is in the interval [0, 1], and the sum of
   * probabilities of all actions for a given state has to equal 1 */
  Scalar probability(Tensor state, Tensor action);

  /** @param state
   * @return distribution over all possible actions for given state */
  Tensor pdf(Tensor state);

  /** @param state
   * @param discreteModel
   * @return */
  default Tensor sample(Tensor state) {
    DiscreteModel discreteModel = discreteModel();
    Tensor pdf = pdf(state);
    Distribution distribution = CategoricalDistribution.fromUnscaledPDF(pdf);
    int index = Scalars.intValueExact(RandomVariate.of(distribution));
    return discreteModel.actions(state).ref(index);
  }
}
