// code by jph
package ch.alpine.subare.td;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.pol.PolicyBase;
import ch.alpine.subare.pol.PolicyType;
import ch.alpine.subare.pol.StateActionCounter;
import ch.alpine.subare.rate.ConstantLearningRate;
import ch.alpine.subare.rate.DefaultLearningRate;
import ch.alpine.subare.rate.LearningRate;
import ch.alpine.subare.util.DiscreteStateActionCounter;
import ch.alpine.subare.util.ExploringStarts;
import ch.alpine.subare.util.SimpleTestModel;
import ch.alpine.subare.util.SimpleTestModels;
import ch.alpine.subare.util.StateAction;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.tensor.RealScalar;

class SarsaTest {
  @ParameterizedTest
  @EnumSource
  void testConstantOneExact(SarsaType sarsaType) {
    DiscreteModel discreteModel = SimpleTestModel.INSTANCE;
    LearningRate learningRate = ConstantLearningRate.one();
    DiscreteQsa qsa = DiscreteQsa.build(discreteModel);
    StateActionCounter sac = new DiscreteStateActionCounter();
    PolicyBase policy = PolicyType.EGREEDY.bestEquiprobable(discreteModel, qsa, sac);
    Sarsa sarsa = sarsaType.sarsa(discreteModel, learningRate, qsa, sac, policy);
    assertFalse(sarsa.sac().isEncountered(StateAction.key(RealScalar.ZERO, RealScalar.ONE)));
    ExploringStarts.batch(discreteModel, policy, 2, sarsa); // nstep > 1 required
    // DiscreteUtils.print(qsa);
    SimpleTestModels._checkExact(qsa);
    assertTrue(sarsa.sac().isEncountered(StateAction.key(RealScalar.ZERO, RealScalar.ONE)));
  }

  @ParameterizedTest
  @EnumSource
  void testConstantNonOneExact(SarsaType sarsaType) {
    DiscreteModel discreteModel = SimpleTestModel.INSTANCE;
    DiscreteQsa qsa = DiscreteQsa.build(discreteModel);
    LearningRate learningRate = ConstantLearningRate.of(RealScalar.of(.8));
    StateActionCounter sac = new DiscreteStateActionCounter();
    PolicyBase policy = PolicyType.EGREEDY.bestEquiprobable(discreteModel, qsa, sac);
    Sarsa sarsa = sarsaType.sarsa(discreteModel, learningRate, qsa, sac, policy);
    assertFalse(sarsa.sac().isEncountered(StateAction.key(RealScalar.ZERO, RealScalar.ONE)));
    ExploringStarts.batch(discreteModel, policy, 2, sarsa); // nstep > 1 required
    // DiscreteUtils.print(qsa);
    SimpleTestModels._checkExact(qsa);
    assertTrue(sarsa.sac().isEncountered(StateAction.key(RealScalar.ZERO, RealScalar.ONE)));
  }

  @ParameterizedTest
  @EnumSource
  void testDefaultExact(SarsaType sarsaType) {
    DiscreteModel discreteModel = SimpleTestModel.INSTANCE;
    LearningRate learningRate = DefaultLearningRate.of(1.5, 0.6);
    DiscreteQsa qsa = DiscreteQsa.build(discreteModel);
    StateActionCounter sac = new DiscreteStateActionCounter();
    PolicyBase policy = PolicyType.EGREEDY.bestEquiprobable(discreteModel, qsa, sac);
    Sarsa sarsa = sarsaType.sarsa(discreteModel, learningRate, qsa, sac, policy);
    assertFalse(sarsa.sac().isEncountered(StateAction.key(RealScalar.ZERO, RealScalar.ONE)));
    ExploringStarts.batch(discreteModel, policy, 2, sarsa); // nstep > 1 required
    // DiscreteUtils.print(qsa);
    SimpleTestModels._checkExact(qsa);
    assertTrue(sarsa.sac().isEncountered(StateAction.key(RealScalar.ZERO, RealScalar.ONE)));
  }
}
