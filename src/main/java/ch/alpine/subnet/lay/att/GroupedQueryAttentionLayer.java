// code by gemini
package ch.alpine.subnet.lay.att;

import java.util.ArrayList;
import java.util.List;
import java.util.random.RandomGenerator;
import java.util.stream.IntStream;

import ch.alpine.subnet.lay.AbstractTrainableNetLayer;
import ch.alpine.subnet.lay.TrainableNetLayer;
import ch.alpine.tensor.DoubleScalar;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.TensorZip;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.ConstantArray;
import ch.alpine.tensor.alg.Join;
import ch.alpine.tensor.alg.Transpose;
import ch.alpine.tensor.ext.Cache;
import ch.alpine.tensor.io.MathematicaFormat;
import ch.alpine.tensor.mat.MatrixDotTranspose;
import ch.alpine.tensor.nrm.SoftmaxVector;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;
import ch.alpine.tensor.sca.pow.Sqrt;

public class GroupedQueryAttentionLayer extends AbstractTrainableNetLayer {
  private static final Scalar NEG_INF = RealScalar.of(-1e9);

  private record HeadCache(Tensor qRot, Tensor kRot, Tensor v, Tensor p, Tensor pv) {
  }

  private record StepCache(Tensor x, List<HeadCache> heads, Tensor concat) {
  }

  public static TrainableNetLayer of(int d_model, int numQueryHeads, int numKvHeads, int d_head, boolean causal, boolean rope) {
    return new GroupedQueryAttentionLayer(d_model, numQueryHeads, numKvHeads, d_head, causal, rope, 10000.0);
  }

  public static TrainableNetLayer of(int d_model, int numQueryHeads, int numKvHeads, int d_head, boolean causal, boolean rope, double base) {
    return new GroupedQueryAttentionLayer(d_model, numQueryHeads, numKvHeads, d_head, causal, rope, base);
  }

  private final int d_model;
  private final int numQueryHeads;
  private final int numKvHeads;
  private final int groupSize;
  private final int d_head;
  private final boolean causal;
  private final boolean rope;
  private final Scalar scale;
  private final Cache<Integer, Tensor> cosSinCache;
  private Tensor Wq;
  private Tensor Wk;
  private Tensor Wv;
  private Tensor Wo;
  private transient List<StepCache> caches;
  private transient Tensor gWq;
  private transient Tensor gWk;
  private transient Tensor gWv;
  private transient Tensor gWo;

  GroupedQueryAttentionLayer(int d_model, int numQueryHeads, int numKvHeads, int d_head, boolean causal, boolean rope, double base) {
    if (numQueryHeads <= 0 || numKvHeads <= 0 || numQueryHeads % numKvHeads != 0)
      throw new IllegalArgumentException("numQueryHeads must be a positive multiple of numKvHeads: " + numQueryHeads + " vs " + numKvHeads);
    if (rope && d_head % 2 != 0)
      throw new IllegalArgumentException("d_head must be even for RoPE: " + d_head);
    this.d_model = d_model;
    this.numQueryHeads = numQueryHeads;
    this.numKvHeads = numKvHeads;
    this.groupSize = numQueryHeads / numKvHeads;
    this.d_head = d_head;
    this.causal = causal;
    this.rope = rope;
    this.scale = Sqrt.FUNCTION.apply(DoubleScalar.of(d_head)).reciprocal();
    this.cosSinCache = rope ? Cache.of(new CosSinTable(d_head, base), 64) : null;
    List<Integer> qDims = List.of(numQueryHeads, d_model, d_head);
    List<Integer> kvDims = List.of(numKvHeads, d_model, d_head);
    Wq = ConstantArray.of(DoubleScalar.INDETERMINATE, qDims);
    Wk = ConstantArray.of(DoubleScalar.INDETERMINATE, kvDims);
    Wv = ConstantArray.of(DoubleScalar.INDETERMINATE, kvDims);
    Wo = ConstantArray.of(DoubleScalar.INDETERMINATE, List.of(numQueryHeads * d_head, d_model));
  }

  private Tensor applyRope(Tensor qk, Tensor cosSin, boolean transpose) {
    int tLen = qk.length();
    int half = d_head / 2;
    Tensor out = Tensors.reserve(tLen);
    for (int pos = 0; pos < tLen; ++pos) {
      Tensor vec = qk.ref(pos);
      Tensor csRow = cosSin.ref(pos);
      Tensor rot = Tensors.reserve(d_head);
      for (int m = 0; m < half; ++m) {
        Scalar a = vec.Get(2 * m);
        Scalar b = vec.Get(2 * m + 1);
        Scalar c = csRow.Get(m, 0);
        Scalar s = csRow.Get(m, 1);
        if (!transpose) {
          rot.append(a.multiply(c).subtract(b.multiply(s)));
          rot.append(a.multiply(s).add(b.multiply(c)));
        } else {
          rot.append(a.multiply(c).add(b.multiply(s)));
          rot.append(b.multiply(c).subtract(a.multiply(s)));
        }
      }
      out.append(rot);
    }
    return out;
  }

  private Tensor softmaxBackward(Tensor probs, Tensor dProbs, int tLen) {
    Tensor dS = Array.numericZeros(tLen, tLen);
    for (int i = 0; i < tLen; ++i) {
      Tensor pRow = probs.ref(i);
      Tensor dpRow = dProbs.ref(i);
      Scalar dotPdp = (Scalar) pRow.dot(dpRow);
      for (int j = 0; j < tLen; ++j)
        if (!causal || j <= i)
          dS.set(pRow.Get(j).multiply(dpRow.Get(j).subtract(dotPdp)), i, j);
    }
    return dS;
  }

  private record KvCache(Tensor kRot, Tensor v) {
  }

  private StepCache attendSingle(Tensor x) {
    int tLen = x.length();
    Tensor cosSin = rope ? cosSinCache.apply(tLen) : null;
    List<KvCache> kvCaches = new ArrayList<>(numKvHeads);
    for (int kv = 0; kv < numKvHeads; ++kv) {
      Tensor kRot = x.dot(Wk.ref(kv));
      Tensor v = x.dot(Wv.ref(kv));
      if (rope)
        kRot = applyRope(kRot, cosSin, false);
      kvCaches.add(new KvCache(kRot, v));
    }
    List<HeadCache> headCaches = new ArrayList<>(numQueryHeads);
    List<Tensor> pvs = new ArrayList<>(numQueryHeads);
    for (int h = 0; h < numQueryHeads; ++h) {
      KvCache kvc = kvCaches.get(h / groupSize);
      Tensor qRot = x.dot(Wq.ref(h));
      if (rope)
        qRot = applyRope(qRot, cosSin, false);
      Tensor scores = MatrixDotTranspose.of(qRot, kvc.kRot()).multiply(scale);
      if (causal)
        for (int i = 0; i < tLen; ++i)
          for (int j = i + 1; j < tLen; ++j)
            scores.set(NEG_INF, i, j);
      Tensor p = TensorMap.of(SoftmaxVector::of, scores);
      Tensor pv = p.dot(kvc.v());
      headCaches.add(new HeadCache(qRot, kvc.kRot(), kvc.v(), p, pv));
      pvs.add(pv);
    }
    return new StepCache(x, headCaches, Join.of(1, pvs));
  }
  // private StepCache attendSingle2(Tensor x) {
  // int tLen = x.length();
  // Tensor cosSin = rope ? cosSinCache.apply(tLen) : null;
  // List<HeadCache> headCaches = new ArrayList<>(numQueryHeads);
  // List<Tensor> pvs = new ArrayList<>(numQueryHeads);
  // for (int h = 0; h < numQueryHeads; ++h) {
  // int kv = h / groupSize;
  // Tensor qRot = x.dot(Wq.ref(h));
  // Tensor kRot = x.dot(Wk.ref(kv));
  // Tensor v = x.dot(Wv.ref(kv));
  // if (rope) {
  // qRot = applyRope(qRot, cosSin, false);
  // kRot = applyRope(kRot, cosSin, false);
  // }
  // Tensor scores = MatrixDotTranspose.of(qRot, kRot).multiply(scale);
  // if (causal)
  // for (int i = 0; i < tLen; ++i)
  // for (int j = i + 1; j < tLen; ++j)
  // scores.set(NEG_INF, i, j);
  // Tensor p = TensorMap.of(SoftmaxVector::of, scores);
  // Tensor pv = p.dot(v);
  // headCaches.add(new HeadCache(qRot, kRot, v, p, pv));
  // pvs.add(pv);
  // }
  // return new StepCache(x, headCaches, Join.of(1, pvs));
  // }

  private Tensor backSingle(Tensor gradOutput, StepCache cache) {
    int tLen = cache.x().length();
    Tensor cosSin = rope ? cosSinCache.apply(tLen) : null;
    gWo = gWo.add(Transpose.of(cache.concat()).dot(gradOutput));
    Tensor dConcat = MatrixDotTranspose.of(gradOutput, Wo);
    Tensor dX = Array.numericZeros(tLen, d_model);
    Tensor xT = Transpose.of(cache.x());
    for (int h = 0; h < numQueryHeads; ++h) {
      int kv = h / groupSize;
      HeadCache hc = cache.heads().get(h);
      int start = h * d_head;
      Tensor dPv = Tensor.of(IntStream.range(0, tLen).mapToObj(i -> dConcat.ref(i).extract(start, start + d_head)), tLen);
      Tensor dP = MatrixDotTranspose.of(dPv, hc.v());
      Tensor dV = Transpose.of(hc.p()).dot(dPv);
      Tensor scaledDs = softmaxBackward(hc.p(), dP, tLen).multiply(scale);
      Tensor dQRot = scaledDs.dot(hc.kRot());
      Tensor dKRot = Transpose.of(scaledDs).dot(hc.qRot());
      Tensor dQ = dQRot;
      Tensor dK = dKRot;
      if (rope) {
        dQ = applyRope(dQRot, cosSin, true);
        dK = applyRope(dKRot, cosSin, true);
      }
      gWq.set(gWq.ref(h).add(xT.dot(dQ)), h);
      gWk.set(gWk.ref(kv).add(xT.dot(dK)), kv);
      gWv.set(gWv.ref(kv).add(xT.dot(dV)), kv);
      dX = dX.add(MatrixDotTranspose.of(dQ, Wq.ref(h))) //
          .add(MatrixDotTranspose.of(dK, Wk.ref(kv))) //
          .add(MatrixDotTranspose.of(dV, Wv.ref(kv)));
    }
    return dX;
  }

  private void resetGradients() {
    List<Integer> qDims = List.of(numQueryHeads, d_model, d_head);
    List<Integer> kvDims = List.of(numKvHeads, d_model, d_head);
    gWq = Array.numericZeros(qDims);
    gWk = Array.numericZeros(kvDims);
    gWv = Array.numericZeros(kvDims);
    gWo = Array.numericZeros(numQueryHeads * d_head, d_model);
  }

  @Override
  public Tensor forward(Tensor x) {
    StepCache stepCache = attendSingle(x);
    caches = List.of(stepCache);
    return stepCache.concat().dot(Wo);
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    int length = X.length();
    List<StepCache> stepCaches = new ArrayList<>(length);
    List<Tensor> outputs = new ArrayList<>(length);
    for (int i = 0; i < length; ++i) {
      StepCache sc = attendSingle(X.ref(i));
      stepCaches.add(sc);
      outputs.add(sc.concat().dot(Wo));
    }
    caches = stepCaches;
    return Tensor.of(outputs.stream(), length);
  }

  @Override
  public Tensor back(Tensor gradOutput) {
    resetGradients();
    return backSingle(gradOutput, caches.get(0));
  }

  @Override
  public Tensor backBatch(Tensor gradOutput) {
    resetGradients();
    return TensorZip.of(this::backSingle, gradOutput, caches);
  }

  @Override
  public void initialize(RandomGenerator randomGenerator) {
    Scalar sigma = Sqrt.FUNCTION.apply(RealScalar.of(2.0 / d_model));
    Distribution distribution = NormalDistribution.of(sigma.zero(), sigma);
    List<Integer> qDims = List.of(numQueryHeads, d_model, d_head);
    List<Integer> kvDims = List.of(numKvHeads, d_model, d_head);
    Wq = RandomVariate.of(distribution, randomGenerator, qDims);
    Wk = RandomVariate.of(distribution, randomGenerator, kvDims);
    Wv = RandomVariate.of(distribution, randomGenerator, kvDims);
    Scalar oSigma = Sqrt.FUNCTION.apply(RealScalar.of(2.0 / (numQueryHeads * d_head)));
    Wo = RandomVariate.of(NormalDistribution.of(oSigma.zero(), oSigma), randomGenerator, List.of(numQueryHeads * d_head, d_model));
  }

  @Override
  public Tensor parameters() {
    return Tensors.byRef(Wq, Wk, Wv, Wo);
  }

  @Override
  public Tensor gradient(boolean decayInLoss) {
    Tensor regGrad = netRegularization.gradient(decayInLoss, parameters());
    return Tensors.byRef( //
        gWq.add(regGrad.ref(0)), //
        gWk.add(regGrad.ref(1)), //
        gWv.add(regGrad.ref(2)), //
        gWo.add(regGrad.ref(3)));
  }

  @Override
  public void step(Tensor delta, boolean decayInLoss, Scalar eta) {
    Tensor W = parameters();
    Tensor dW = netRegularization.addSneakDecay(delta, decayInLoss, W);
    W = W.add(dW.multiply(eta.negate()));
    // ---
    Wq = W.ref(0);
    Wk = W.ref(1);
    Wv = W.ref(2);
    Wo = W.ref(3);
  }

  @Override
  public String toString() {
    StringBuilder stringBuilder = new StringBuilder();
    stringBuilder.append(numKvHeads).append(", ").append(d_head);
    if (causal)
      stringBuilder.append(", causal");
    if (rope)
      stringBuilder.append(", rope");
    return MathematicaFormat.concise("GroupedQueryAttention", d_model, numQueryHeads, stringBuilder, netRegularization);
  }
}
