// code by jph
package ch.alpine.subnet.lay.red;

import java.io.Serializable;

import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.io.MathematicaFormat;

/** used in attention
 * 
 * <p>Quick Rule of ThumbDefault for sequence-level readout: Start with length - 1
 * for both GRU and SelfAttention so you don't accidentally drop late tokens (like
 * when ExtractLayer[4] was used on a length = 6 sequence). Query-anchored readout
 * in SelfAttention: If a specific index always holds the query/summary token and
 * causal is off, that index is also natural—just stay consistent when you change
 * length or reverse inputs.
 * 
 * <p>inspired by
 * <a href="https://reference.wolfram.com/language/ref/ExtractLayer.html">ExtractLayer</a> */
public class Extract1Layer implements NetLayer, Serializable {
  private final int index;
  private transient Tensor inputCache;

  public Extract1Layer(int index) {
    this.index = index;
  }

  @Override
  public Tensor forward(Tensor x) {
    return (inputCache = x).get(Tensor.ALL, index);
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    return (inputCache = X).get(Tensor.ALL, Tensor.ALL, index);
  }

  @Override
  public Tensor back(Tensor gradOutput) {
    Tensor gradIn = Array.numericZeros(Dimensions.of(inputCache));
    gradIn.set(gradOutput, Tensor.ALL, index);
    return gradIn;
  }

  @Override
  public Tensor backBatch(Tensor gradOutput) {
    Tensor gradIn = Array.numericZeros(Dimensions.of(inputCache));
    gradIn.set(gradOutput, Tensor.ALL, Tensor.ALL, index);
    return gradIn;
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("Extract1Layer", index);
  }
}
