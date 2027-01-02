// code by jph
package ch.alpine.subare.pol;

import ch.alpine.extern.Cache;
import ch.alpine.extern.Integers;
import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.util.StateAction;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.subare.val.DiscreteValueFunctions;
import ch.alpine.subare.val.QsaInterface;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.chq.AffineVectorQ;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.d.CategoricalDistribution;
import ch.alpine.tensor.red.FirstPosition;

public enum Policies {
  ;
  /** @param state
   * @return
   * @throws Exception if state is terminal */
  public static Tensor sample(Policy policy, Tensor state) {
    DiscreteModel discreteModel = policy.discreteModel();
    Tensor actions = discreteModel.actions(state);
    Integers.requirePositive(actions.length());
    Tensor pdf = policy.pdf(state);
    AffineVectorQ.INSTANCE.require(pdf);
    Distribution distribution = CategoricalDistribution.fromUnscaledPDF(pdf);
    int index = Scalars.intValueExact(RandomVariate.of(distribution));
    return actions.ref(index);
  }

  public static void print(Policy policy, Tensor states) {
    IO.println("possible actions according to policy:");
    for (Tensor state : states)
      IO.println(state + " -> " + possibleActions(policy, state));
  }

  /** useful for export to Mathematica
   * 
   * @param states
   * @return list of state action pairs that are optimal with respect to ... */
  public static Tensor flatten(Policy policy, Tensor states) {
    Tensor result = Tensors.empty();
    for (Tensor state : states) {
      Tensor actions = possibleActions(policy, state);
      actions.forEach(action -> result.append(StateAction.key(state, action)));
    }
    return result;
  }

  public static Tensor possibleActions(Policy policy, Tensor state) {
    DiscreteModel discreteModel = policy.discreteModel();
    Tensor actions = discreteModel.actions(state);
    Tensor result = Tensors.empty();
    if (!Tensors.isEmpty(actions)) {
      Tensor pdf = policy.pdf(state);
      Integers.requireEquals(actions.length(), pdf.length());
      for (int i = 0; i < pdf.length(); ++i)
        if (Scalars.nonZero(pdf.Get(i)))
          result.append(actions.get(i));
    }
    return result;
  }

  /** function builds a {@link DiscreteQsa} where the state-action values are
   * the evaluation of the bi-function {@link Policy#probability(Tensor, Tensor)}.
   * 
   * @param discreteModel
   * @param policy
   * @return */
  public static DiscreteQsa toQsa(Policy policy) {
    DiscreteModel discreteModel = policy.discreteModel();
    DiscreteQsa qsa = DiscreteQsa.build(discreteModel);
    Cache<Tensor, Tensor> cache = Cache.of(policy::pdf, qsa.keys().length());
    return qsa.create(qsa.keys().stream() //
        .map(sap -> {
          Tensor state = sap.ref(0);
          Tensor pdf = cache.apply(state);
          Tensor actions = discreteModel.actions(state);
          int index = FirstPosition.of(actions, sap.ref(1)).getAsInt();
          return pdf.Get(index);
        }));
  }

  /** @param discreteModel
   * @param pi1
   * @param pi2
   * @return true, if pi1 and pi2 are equal for all state-action pairs */
  public static boolean equals(Policy pi1, Policy pi2) {
    DiscreteModel discreteModel = pi1.discreteModel();
    for (Tensor state : discreteModel.allStates()) {
      Tensor value1 = pi1.pdf(state);
      Tensor value2 = pi2.pdf(state);
      if (!value1.equals(value2))
        return false;
    }
    return true;
  }

  /** @param discreteModel
   * @param pi1
   * @param pi2
   * @return distance between probabilities */
  // not used yet
  public static Scalar p_distance(Policy pi1, Policy pi2) {
    return DiscreteValueFunctions.distance( //
        toQsa(pi1), //
        toQsa(pi2));
  }

  // not used yet
  public static Scalar expectedQvalue(QsaInterface qsa, Policy policy) {
    DiscreteModel discreteModel = policy.discreteModel();
    Scalar sum = RealScalar.ZERO;
    for (Tensor state : discreteModel.allStates()) {
      Tensor pdf = policy.pdf(state);
      Tensor values = Tensor.of(discreteModel.actions(state).stream().map(action -> qsa.value(state, action)));
      sum = sum.add(pdf.dot(values));
    }
    return sum;
  }
}
