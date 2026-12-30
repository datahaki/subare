// code by jph
package ch.alpine.subare.util;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.List;

import org.junit.jupiter.api.Test;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.api.SaResult;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;

class LossTest {
  static DiscreteModel create14() {
    return new DiscreteModel() {
      @Override
      public Scalar gamma() {
        return null;
      }

      @Override
      public Tensor allStates() {
        return Tensors.vector(0);
      }

      @Override
      public Tensor actions(Tensor state) {
        return Tensors.vector(0, 1, 2, 3);
      }

      @Override
      public StepRecord sample(Tensor state, Tensor action) {
        return null;
      }

      @Override
      public List<SaResult> saResults(Tensor state, Tensor action) {
        throw new UnsupportedOperationException();
      }

      @Override
      public Tensor startStates() {
        return Tensors.vector(0);
      }
    };
  }

  @Test
  void testAccumulation0() {
    DiscreteModel discreteModel = create14();
    DiscreteQsa ref = DiscreteQsa.build(discreteModel).create(Tensors.vector(0, 0, 0, 0).stream());
    DiscreteQsa qsa = DiscreteQsa.build(discreteModel).create(Tensors.vector(0, 0, 0, 0).stream());
    Scalar scalar = Loss.accumulation(discreteModel, ref, qsa);
    assertEquals(scalar, RealScalar.ZERO);
  }

  @Test
  void testAccumulation1() {
    DiscreteModel discreteModel = create14();
    DiscreteQsa ref = DiscreteQsa.build(discreteModel).create(Tensors.vector(0, 0, 1, 0).stream());
    DiscreteQsa qsa = DiscreteQsa.build(discreteModel).create(Tensors.vector(1, 0, 2, -2).stream());
    Scalar scalar = Loss.accumulation(discreteModel, ref, qsa);
    assertEquals(scalar, RealScalar.ZERO);
  }

  @Test
  void testAccumulation2() {
    DiscreteModel discreteModel = create14();
    DiscreteQsa ref = DiscreteQsa.build(discreteModel).create(Tensors.vector(0, 0, 1, 0).stream());
    DiscreteQsa qsa = DiscreteQsa.build(discreteModel).create(Tensors.vector(2, 0, 2, -2).stream());
    Scalar scalar = Loss.accumulation(discreteModel, ref, qsa);
    assertEquals(scalar, Rational.HALF);
  }

  @Test
  void testAccumulation3() {
    DiscreteModel discreteModel = create14();
    DiscreteQsa ref = DiscreteQsa.build(discreteModel).create(Tensors.vector(0, 0, 1, 0).stream());
    DiscreteQsa qsa = DiscreteQsa.build(discreteModel).create(Tensors.vector(2, 2, 1.5, 2).stream());
    Scalar scalar = Loss.accumulation(discreteModel, ref, qsa);
    assertEquals(scalar, RealScalar.ONE);
  }
}
