// code by jph
package ch.alpine.subare.pol;

import ch.alpine.extern.Integers;
import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.val.QsaInterface;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.chq.AffineVectorQ;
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

  /** @param state
   * @return probability distribution over all possible actions for given state
   * empty tensor if state is terminal */
  Tensor pdf(Tensor state);

  /** @param state
   * @return
   * @throws Exception if state is terminal */
  default Tensor sample(Tensor state) {
    DiscreteModel discreteModel = discreteModel();
    Tensor actions = discreteModel.actions(state);
    Integers.requirePositive(actions.length());
    Tensor pdf = pdf(state);
    AffineVectorQ.INSTANCE.require(pdf);
    Distribution distribution = CategoricalDistribution.fromUnscaledPDF(pdf);
    int index = Scalars.intValueExact(RandomVariate.of(distribution));
    return actions.ref(index);
  }
}
