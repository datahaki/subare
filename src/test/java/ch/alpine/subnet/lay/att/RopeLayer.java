// code by gemini
package ch.alpine.subnet.lay.att;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;

import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.io.MathematicaFormat;
import ch.alpine.tensor.sca.pow.Power;
import ch.alpine.tensor.sca.tri.Cos;
import ch.alpine.tensor.sca.tri.Sin;

/** Stateless Rotary Position Embedding (RoPE) layer for tensors of shape
 * {@code {length, d_k}} or {@code {batch, length, d_k}}. */
 class RopeLayer implements NetLayer, Serializable {
  private static final Scalar _0 = RealScalar.of(0.0);
  private static final Scalar ROPE_BASE = RealScalar.of(10000.0);

  private record TrigCache(Tensor cos, Tensor sin) {
  }

  public static RopeLayer of(int d_k) {
    return new RopeLayer(d_k);
  }

  private final int d_k;
  private final Tensor invFreq;
  private transient List<TrigCache> trigCaches;

  protected RopeLayer(int d_k) {
    if (d_k % 2 != 0) {
      throw new IllegalArgumentException("d_k must be even for RoPE: " + d_k);
    }
    this.d_k = d_k;
    int half = d_k / 2;
    this.invFreq = Tensors.vector( //
        m -> Power.of(ROPE_BASE, RealScalar.of(-2.0 * m / d_k)), half);
  }

  private TrigCache buildTrigCache(int tLen) {
    int half = d_k / 2;
    Tensor cos = Array.same(_0, List.of(tLen, half));
    Tensor sin = Array.same(_0, List.of(tLen, half));
    for (int i = 0; i < tLen; i++) {
      Scalar pos = RealScalar.of(i);
      for (int m = 0; m < half; m++) {
        Scalar theta = pos.multiply(invFreq.Get(m));
        cos.set(Cos.FUNCTION.apply(theta), i, m);
        sin.set(Sin.FUNCTION.apply(theta), i, m);
      }
    }
    return new TrigCache(cos, sin);
  }

  private Tensor rotateWithCache(Tensor mat, TrigCache trig, boolean inverse) {
    int tLen = mat.length();
    int half = d_k / 2;
    Tensor out = Array.same(_0, List.of(tLen, d_k));
    for (int i = 0; i < tLen; i++) {
      for (int m = 0; m < half; m++) {
        Scalar cos = trig.cos().Get(i, m);
        Scalar sin = inverse ? trig.sin().Get(i, m).negate() : trig.sin().Get(i, m);
        int c0 = 2 * m;
        int c1 = c0 + 1;
        Scalar u0 = mat.Get(i, c0);
        Scalar u1 = mat.Get(i, c1);
        out.set(u0.multiply(cos).subtract(u1.multiply(sin)), i, c0);
        out.set(u0.multiply(sin).add(u1.multiply(cos)), i, c1);
      }
    }
    return out;
  }

  @Override // from NetLayer
  public Tensor forward(Tensor x) {
    TrigCache trig = buildTrigCache(x.length());
    trigCaches = List.of(trig);
    return rotateWithCache(x, trig, false);
  }

  @Override // from NetLayer
  public Tensor forwardBatch(Tensor X) {
    int batchSize = X.length();
    
    int tLen = X.get(0).length();
    TrigCache trig = buildTrigCache(tLen);
    List<TrigCache> list = new ArrayList<>(batchSize);
    Tensor out = Array.same(_0, List.of(batchSize, tLen, d_k));
    for (int b = 0; b < batchSize; b++) {
      list.add(trig);
      out.set(rotateWithCache(X.get(b), trig, false), b);
    }
    trigCaches = list;
    return out;
  }

  @Override // from NetLayer
  public Tensor back(Tensor gradOutput) {
    return rotateWithCache(gradOutput, trigCaches.get(0), true);
  }

  @Override // from NetLayer
  public Tensor backBatch(Tensor gradOutput) {
    int batchSize = gradOutput.length();
    int tLen = gradOutput.get(0).length();
    Tensor gradInput = Array.same(_0, List.of(batchSize, tLen, d_k));
    for (int b = 0; b < batchSize; b++) {
      gradInput.set(rotateWithCache(gradOutput.get(b), trigCaches.get(b), true), b);
    }
    return gradInput;
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("RopeLayer", d_k);
  }
}
