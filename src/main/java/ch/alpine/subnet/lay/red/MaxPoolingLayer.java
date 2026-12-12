// code by gemini
package ch.alpine.subnet.lay.red;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;

import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.io.MathematicaFormat;

public class MaxPoolingLayer implements NetLayer, Serializable {
  private transient Tensor inputCache;
  private transient List<int[]> argmaxCaches;

  private static Tensor poolSingle(Tensor seq, int[] argmaxT) {
    int tLen = seq.length();
    Tensor first = seq.ref(0);
    int d = first.length();
    Scalar[] bestVals = new Scalar[d];
    for (int j = 0; j < d; ++j) {
      bestVals[j] = first.Get(j);
      argmaxT[j] = 0;
    }
    for (int t = 1; t < tLen; ++t) {
      Tensor row = seq.ref(t);
      for (int j = 0; j < d; ++j) {
        Scalar cur = row.Get(j);
        if (Scalars.lessThan(bestVals[j], cur)) {
          bestVals[j] = cur;
          argmaxT[j] = t;
        }
      }
    }
    return Tensors.of(bestVals);
  }

  private static void scatterSingle(Tensor gradIn, Tensor gOut, int[] argmaxT, int batchIdx) {
    int d = gOut.length();
    for (int j = 0; j < d; ++j) {
      int t = argmaxT[j];
      if (batchIdx < 0)
        gradIn.set(gradIn.Get(t, j).add(gOut.Get(j)), t, j);
      else
        gradIn.set(gradIn.get(batchIdx, t, j).add(gOut.Get(j)), batchIdx, t, j);
    }
  }

  @Override
  public Tensor forward(Tensor x) {
    inputCache = x;
    int[] argmaxT = new int[x.ref(0).length()];
    argmaxCaches = List.of(argmaxT);
    return poolSingle(x, argmaxT);
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    inputCache = X;
    int batchSize = X.length();
    List<int[]> caches = new ArrayList<>(batchSize);
    Tensor out = Tensors.reserve(batchSize);
    for (int b = 0; b < batchSize; ++b) {
      Tensor seq = X.ref(b);
      int[] argmaxT = new int[seq.ref(0).length()];
      out.append(poolSingle(seq, argmaxT));
      caches.add(argmaxT);
    }
    argmaxCaches = caches;
    return out;
  }

  @Override
  public Tensor back(Tensor gradOutput) {
    Tensor gradIn = Array.numericZeros(Dimensions.of(inputCache));
    scatterSingle(gradIn, gradOutput, argmaxCaches.get(0), -1);
    return gradIn;
  }

  @Override
  public Tensor backBatch(Tensor gradOutput) {
    Tensor gradIn = Array.numericZeros(Dimensions.of(inputCache));
    int batchSize = gradOutput.length();
    for (int b = 0; b < batchSize; ++b)
      scatterSingle(gradIn, gradOutput.ref(b), argmaxCaches.get(b), b);
    return gradIn;
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("MaxPoolingLayer");
  }
}
