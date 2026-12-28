// code by jph
package ch.alpine.subare.mc;

import org.junit.jupiter.api.Test;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.pol.Policy;
import ch.alpine.subare.pol.PolicyType;
import ch.alpine.subare.util.ExploringStarts;
import ch.alpine.subare.util.SimpleTestModel;
import ch.alpine.subare.util.SimpleTestModels;

class MonteCarloExploringStartsTest {
  @Test
  void testSimple() {
    DiscreteModel discreteModel = SimpleTestModel.INSTANCE;
    MonteCarloExploringStarts mces = new MonteCarloExploringStarts(discreteModel);
    Policy policy = PolicyType.EGREEDY.bestEquiprobable(discreteModel, mces.qsa(), mces.sac());
    ExploringStarts.batch(discreteModel, policy, mces);
    // DiscreteUtils.print(mces.qsa());
    SimpleTestModels._checkExact(mces.qsa());
  }
}
