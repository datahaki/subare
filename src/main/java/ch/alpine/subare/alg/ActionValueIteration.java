// code by jph
package ch.alpine.subare.alg;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

import ch.alpine.subare.api.ActionValueInterface;
import ch.alpine.subare.api.AviUtil;
import ch.alpine.subare.api.FullDiscreteModel;
import ch.alpine.subare.api.SaResult;
import ch.alpine.subare.api.StandardModel;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.subare.val.DiscreteQsaSupplier;
import ch.alpine.subare.val.DiscreteValueFunctions;
import ch.alpine.subare.val.QsaInterface;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.chq.AffineVectorQ;
import ch.alpine.tensor.chq.DeterminateScalarQ;
import ch.alpine.tensor.qty.Quantity;
import ch.alpine.tensor.qty.Timing;
import ch.alpine.tensor.red.Max;
import ch.alpine.tensor.sca.Chop;
import ch.alpine.tensor.sca.N;

/** action value iteration: "policy evaluation is stopped after just one sweep"
 * 
 * Exercise 4.10 on p.91
 * 
 * parallel implementation
 * initial values are set to zeros
 * Jacobi style, i.e. updates take effect only in the next iteration */
public class ActionValueIteration extends BaseIteration implements DiscreteQsaSupplier {
  /** @param standardModel */
  public static ActionValueIteration of(StandardModel standardModel) {
    return of(standardModel, standardModel);
  }

  public static ActionValueIteration of(StandardModel standardModel, DiscreteQsa qsa_new) {
    return new ActionValueIteration(standardModel, standardModel, qsa_new);
  }

  /** @param discreteModel
   * @param actionValueInterface */
  public static ActionValueIteration of(FullDiscreteModel discreteModel, ActionValueInterface actionValueInterface) {
    return new ActionValueIteration(discreteModel, actionValueInterface, DiscreteQsa.build(discreteModel));
  }

  /** @param standardModel
   * @param threshold positive
   * @return */
  public static DiscreteQsa solve(StandardModel standardModel, Chop chop) {
    ActionValueIteration actionValueIteration = of(standardModel);
    actionValueIteration.untilBelow(chop);
    return actionValueIteration.qsa();
  }

  // ---
  private final FullDiscreteModel discreteModel;
  private final ActionValueInterface actionValueInterface;
  private Scalar gamma;
  private DiscreteQsa qsa_new;
  private QsaInterface qsa_old;
  private int alternate = 0;

  private ActionValueIteration( //
      FullDiscreteModel discreteModel, ActionValueInterface actionValueInterface, DiscreteQsa qsa_new) {
    this.discreteModel = discreteModel;
    this.actionValueInterface = actionValueInterface;
    this.gamma = discreteModel.gamma();
    this.qsa_new = qsa_new;
    new AviUtil(actionValueInterface).assertConsistent(qsa_new.keys());
  }

  /** state-action values are stored in numeric precision */
  public void setMachinePrecision() {
    gamma = N.DOUBLE.apply(gamma);
  }

  /** perform iteration until values don't change more than threshold
   * 
   * @param chop */
  public void untilBelow(Chop chop) {
    untilBelow(chop, Integer.MAX_VALUE);
  }

  private static final Scalar LIMIT = Quantity.of(3e9, "ns");

  public void untilBelow(Chop chop, int flips) {
    Scalar past = null;
    Timing timing = Timing.started();
    while (true) {
      step();
      final Scalar delta = DiscreteValueFunctions.distance(qsa_new, (DiscreteQsa) qsa_old);
      appendRow(delta);
      if (Scalars.lessThan(LIMIT, timing.nanoSeconds())) // print info if iteration takes longer than 3 seconds
        IO.println(past + " -> " + delta + " " + alternate);
      if (Objects.nonNull(past) && Scalars.lessThan(past, delta))
        if (flips < ++alternate) {
          IO.println("give up at " + past + " -> " + delta);
          break;
        }
      past = delta;
      if (chop.isZero(N.DOUBLE.apply(delta)))
        break;
    }
  }

  /** perform one step of the iteration
   * 
   * @return */
  public void step() {
    qsa_old = qsa_new.copy();
    qsa_new = qsa_new.create(qsa_new.keys().stream() //
        .parallel() //
        .map(pair -> jacobiMax(pair.ref(0), pair.ref(1))));
  }

  private Scalar jacobiMax(Tensor state, Tensor action) {
    List<SaResult> list = actionValueInterface.saResults(state, action);
    Map<Tensor, Scalar> gQn = new HashMap<>();
    for (Tensor next : list.stream().map(SaResult::next).distinct().toList())
      discreteModel.actions(next).stream() //
          .map(actionN -> qsa_new.value(next, actionN)) //
          .filter(DeterminateScalarQ::of) //
          .reduce(Max::of) //
          .ifPresent(max -> gQn.put(next, max.multiply(gamma)));
    Tensor weights = Tensor.of(list.stream().map(SaResult::probability), list.size());
    AffineVectorQ.INSTANCE.require(weights);
    Tensor sequence = Tensor.of(list.stream() //
        .map(saResult -> {
          Scalar value = saResult.expectedReward();
          Scalar max_gamma = gQn.get(saResult.next());
          return Objects.isNull(max_gamma) //
              ? value
              : value.add(max_gamma);
        }), list.size());
    return (Scalar) weights.dot(sequence);
  }

  @Override
  public DiscreteQsa qsa() {
    return qsa_new;
  }
}
