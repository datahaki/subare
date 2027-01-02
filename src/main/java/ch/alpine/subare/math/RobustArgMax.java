// code by jph
package ch.alpine.subare.math;

import java.io.Serializable;
import java.util.List;
import java.util.stream.IntStream;

import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.chq.FiniteTensorQ;
import ch.alpine.tensor.mat.Tolerance;
import ch.alpine.tensor.red.Max;
import ch.alpine.tensor.sca.Chop;

/** RobustArgMax accounts for entries that are numerically close to the maximum and
 * returns the first such close match.
 * 
 * @param chop that performs proximity check to the max via {@link Chop#isClose(Tensor, Tensor)} */
public record RobustArgMax(Chop chop) implements Serializable {
  public static final RobustArgMax DEFAULT = new RobustArgMax(Tolerance.CHOP);

  /** @param vector
   * @return indices of entries that are close to the maximum entry in vector
   * @throws Exception if vector is empty, or not a tensor of rank 1 */
  public List<Integer> list(Tensor vector) {
    return Tensors.isEmpty(vector) //
        ? List.of()
        : stream(vector).boxed().toList();
  }

  private IntStream stream(Tensor vector) {
    Tensor max = Max.of(vector);
    IntStream intStream = IntStream.range(0, vector.length());
    return FiniteTensorQ.of(max) //
        ? intStream.filter(index -> chop.isClose(vector.ref(index), max))
        : intStream.filter(index -> vector.ref(index).equals(max));
  }
}
