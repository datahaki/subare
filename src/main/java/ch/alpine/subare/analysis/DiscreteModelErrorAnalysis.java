// code by fluric
package ch.alpine.subare.analysis;

import ch.alpine.subare.mod.FullDiscreteModel;
import ch.alpine.subare.util.Loss;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.subare.val.DiscreteValueFunctions;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.nrm.Vector2Norm;
import ch.alpine.tensor.nrm.Vector2NormSquared;
import ch.alpine.tensor.red.Total;
import ch.alpine.tensor.sca.pow.Power;

public enum DiscreteModelErrorAnalysis {
  LINEAR_QSA {
    @Override
    public Scalar getError(FullDiscreteModel discreteModel, DiscreteQsa refQsa, DiscreteQsa currentQsa) {
      return DiscreteValueFunctions.distance(refQsa, currentQsa);
    }
  },
  SQUARE_QSA {
    @Override
    public Scalar getError(FullDiscreteModel discreteModel, DiscreteQsa refQsa, DiscreteQsa currentQsa) {
      return Power.of(DiscreteValueFunctions.distance(refQsa, currentQsa, Vector2Norm::of), 2);
    }
  },
  LINEAR_POLICY {
    @Override
    public Scalar getError(FullDiscreteModel discreteModel, DiscreteQsa refQsa, DiscreteQsa currentQsa) {
      // TODO there should probably be ABS somewhere
      return Total.ofVector(Loss.asQsa(discreteModel, refQsa, currentQsa).values());
    }
  },
  SQUARE_POLICY {
    @Override
    public Scalar getError(FullDiscreteModel discreteModel, DiscreteQsa refQsa, DiscreteQsa currentQsa) {
      return Vector2NormSquared.of(Loss.asQsa(discreteModel, refQsa, currentQsa).values());
    }
  };

  /** @param discreteModel
   * @param refQsa
   * @param currentQsa
   * @return */
  public abstract Scalar getError(FullDiscreteModel discreteModel, DiscreteQsa refQsa, DiscreteQsa currentQsa);
}
