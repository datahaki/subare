// code by jph
package ch.alpine.subare.util;

import java.util.function.BinaryOperator;
import java.util.function.Function;
import java.util.stream.Stream;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.subare.val.DiscreteVs;
import ch.alpine.subare.val.QsaInterface;
import ch.alpine.subare.val.VsInterface;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.red.Max;

public enum DiscreteUtils {
  ;
  public static Stream<Tensor> keys(DiscreteModel discreteModel, Tensor states) {
    return discreteModel.allStates().stream() //
        .flatMap(state -> discreteModel.actions(state).stream().map(action -> StateAction.key(state, action)));
  }

  // ---
  /** @param discreteModel
   * @param qsa
   * @param binaryOperator
   * @return */
  public static DiscreteVs reduce( //
      DiscreteModel discreteModel, QsaInterface qsa, BinaryOperator<Scalar> binaryOperator) {
    return DiscreteVs.build(discreteModel.allStates(), //
        TensorMap.of(state -> discreteModel.actions(state).stream() //
            .map(action -> qsa.value(state, action)) //
            .reduce(binaryOperator) //
            .orElse(RealScalar.ZERO), // TODO this is a hack?
            discreteModel.allStates())); // <- assumes greedy policy
  }

  /** compute state value function v(s) based on given action-value function q(s, a)
   * 
   * @param discreteModel
   * @param qsa
   * @return state values */
  public static DiscreteVs createVs(DiscreteModel discreteModel, QsaInterface qsa) {
    return reduce(discreteModel, qsa, Max::of);
  }

  // ---
  public static void print(DiscreteQsa qsa, Function<Scalar, Scalar> round) {
    for (Tensor key : qsa.keys()) {
      Scalar value = qsa.value(key.ref(0), key.ref(1));
      IO.println(key + " " + value.maps(round));
    }
  }

  public static void print(DiscreteQsa qsa) {
    print(qsa, Function.identity());
  }

  // ---
  public static String infoString(DiscreteQsa qsa) {
    StringBuilder stringBuilder = new StringBuilder();
    stringBuilder.append("#{q(s,a)}=").append(qsa.size()).append("\n");
    stringBuilder.append("   min(q)=").append(qsa.getMin()).append("\n");
    stringBuilder.append("   max(q)=").append(qsa.getMax()).append("\n");
    return stringBuilder.toString().trim();
  }

  // ---
  public static void print(DiscreteModel discreteModel, VsInterface vs, Function<Scalar, Scalar> round) {
    for (Tensor key : discreteModel.allStates()) {
      Scalar value = vs.value(key);
      IO.println(key + " " + value.maps(round));
    }
  }

  public static void print(DiscreteVs vs, Function<Scalar, Scalar> round) {
    for (Tensor key : vs.keys()) {
      Scalar value = vs.value(key);
      IO.println(key + " " + value.maps(round));
    }
  }

  public static void print(DiscreteVs vs) {
    print(vs, Function.identity());
  }
}
