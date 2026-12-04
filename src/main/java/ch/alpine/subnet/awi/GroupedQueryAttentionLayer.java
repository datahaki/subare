// code by gemini
package ch.alpine.subnet.awi;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;
import java.util.random.RandomGenerator;

import ch.alpine.subnet.lay.TrainableNetLayer;
import ch.alpine.subnet.reg.L2Regularization;
import ch.alpine.subnet.reg.NetRegularization;
import ch.alpine.tensor.DoubleScalar;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.ConstantArray;
import ch.alpine.tensor.alg.Dot;
import ch.alpine.tensor.alg.Transpose;
import ch.alpine.tensor.api.ScalarUnaryOperator;
import ch.alpine.tensor.ext.PackageTestAccess;
import ch.alpine.tensor.io.MathematicaFormat;
import ch.alpine.tensor.nrm.Vector1Norm;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;
import ch.alpine.tensor.red.Max;
import ch.alpine.tensor.sca.exp.Exp;
import ch.alpine.tensor.sca.pow.Sqrt;

/** Grouped-query self-attention layer without bias. */
public class GroupedQueryAttentionLayer implements TrainableNetLayer, Serializable {
  private static final Scalar _0 = RealScalar.of(0.0);
  private static final Scalar NEG_INF = RealScalar.of(-1e9);

  private record KvCache(Tensor k, Tensor v) {
  }

  private record HeadCache(Tensor q, Tensor p, Tensor y) {
  }

  private record StepCache(Tensor x, List<KvCache> kvGroups, List<HeadCache> heads, Tensor yCat) {
  }

  private record HeadGrad(Tensor dK, Tensor dV, Tensor dX) {
  }

  public static GroupedQueryAttentionLayer of( //
      int d_model, int numHeads, int numKvGroups, int d_k, boolean causal) {
    return new GroupedQueryAttentionLayer(d_model, numHeads, numKvGroups, d_k, causal);
  }

  private final int d_model;
  private final int numHeads;
  private final int numKvGroups;
  private final int headsPerGroup;
  private final int d_k;
  private final boolean causal;
  private final Scalar scale;
  @PackageTestAccess
  Tensor Wq;
  @PackageTestAccess
  Tensor Wk;
  @PackageTestAccess
  Tensor Wv;
  @PackageTestAccess
  Tensor Wo;
  public NetRegularization netRegularization = new L2Regularization(RealScalar.of(0.001));
  private transient List<StepCache> caches;
  transient Tensor outputCache;
  private transient Tensor gWq;
  private transient Tensor gWk;
  private transient Tensor gWv;
  private transient Tensor gWo;

  protected GroupedQueryAttentionLayer( //
      int d_model, int numHeads, int numKvGroups, int d_k, boolean causal) {
    if (numHeads % numKvGroups != 0) {
      throw new IllegalArgumentException(numHeads + " not divisible by " + numKvGroups);
    }
    this.d_model = d_model;
    this.numHeads = numHeads;
    this.numKvGroups = numKvGroups;
    this.headsPerGroup = numHeads / numKvGroups;
    this.d_k = d_k;
    this.causal = causal;
    this.scale = Sqrt.FUNCTION.apply(RealScalar.of(d_k)).reciprocal();
    Wq = ConstantArray.of(DoubleScalar.INDETERMINATE, List.of(numHeads, d_model, d_k));
    List<Integer> kvDims = List.of(numKvGroups, d_model, d_k);
    Wk = ConstantArray.of(DoubleScalar.INDETERMINATE, kvDims);
    Wv = ConstantArray.of(DoubleScalar.INDETERMINATE, kvDims);
    Wo = ConstantArray.of(DoubleScalar.INDETERMINATE, List.of(numHeads * d_k, d_model));
  }

  private static Tensor softmaxRow(Tensor row) {
    Scalar first = row.Get(0);
    Scalar maxVal = row.stream().skip(1).map(Scalar.class::cast).reduce(first, Max::of);
    ScalarUnaryOperator expShift = s -> Exp.FUNCTION.apply(s.subtract(maxVal));
    Tensor expRow = row.maps(expShift);
    return expRow.divide(Vector1Norm.of(expRow));
  }

  private KvCache forwardKvGroup(Tensor x, int g) {
    return new KvCache(x.dot(Wk.get(g)), x.dot(Wv.get(g)));
  }

  private HeadCache forwardHead(Tensor x, KvCache kv, int h) {
    int tLen = x.length();
    Tensor q = x.dot(Wq.get(h));
    Tensor scores = q.dot(Transpose.of(kv.k())).multiply(scale);
    if (causal) {
      for (int i = 0; i < tLen; i++) {
        for (int j = i + 1; j < tLen; j++) {
          scores.set(NEG_INF, i, j);
        }
      }
    }
    Tensor p = Tensor.of(scores.stream().map(GroupedQueryAttentionLayer::softmaxRow));
    Tensor y = p.dot(kv.v());
    return new HeadCache(q, p, y);
  }

  private Tensor attendSingle(Tensor x, int slot) {
    int tLen = x.length();
    List<KvCache> kvGroups = new ArrayList<>(numKvGroups);
    for (int g = 0; g < numKvGroups; g++) {
      kvGroups.add(forwardKvGroup(x, g));
    }
    List<HeadCache> headCaches = new ArrayList<>(numHeads);
    for (int h = 0; h < numHeads; h++) {
      headCaches.add(forwardHead(x, kvGroups.get(h / headsPerGroup), h));
    }
    Tensor yCat = Array.same(_0, List.of(tLen, numHeads * d_k));
    for (int i = 0; i < tLen; i++) {
      for (int h = 0; h < numHeads; h++) {
        Tensor yhRow = headCaches.get(h).y().get(i);
        int base = h * d_k;
        for (int c = 0; c < d_k; c++) {
          yCat.set(yhRow.Get(c), i, base + c);
        }
      }
    }
    caches.set(slot, new StepCache(x, kvGroups, headCaches, yCat));
    return yCat.dot(Wo);
  }

  private HeadGrad backHead(Tensor x, KvCache kv, HeadCache hc, Tensor dYh, int h, int g) {
    int tLen = x.length();
    Tensor dP = dYh.dot(Transpose.of(kv.v()));
    Tensor dV = Transpose.of(hc.p()).dot(dYh);
    Tensor dS = Array.same(_0, List.of(tLen, tLen));
    for (int i = 0; i < tLen; i++) {
      Tensor pRow = hc.p().get(i);
      Tensor dpRow = dP.get(i);
      Scalar dotPdp = (Scalar) Dot.of(pRow, dpRow);
      for (int j = 0; j < tLen; j++) {
        if (!causal || j <= i) {
          Scalar diff = dpRow.Get(j).subtract(dotPdp);
          dS.set(pRow.Get(j).multiply(diff), i, j);
        }
      }
    }
    Tensor scaledDs = dS.multiply(scale);
    Tensor dQ = scaledDs.dot(kv.k());
    Tensor dK = Transpose.of(scaledDs).dot(hc.q());
    Tensor xT = Transpose.of(x);
    gWq.set(gWq.get(h).add(xT.dot(dQ)), h);
    Tensor dX = dQ.dot(Transpose.of(Wq.get(h))) //
        .add(dK.dot(Transpose.of(Wk.get(g)))) //
        .add(dV.dot(Transpose.of(Wv.get(g))));
    return new HeadGrad(xT.dot(dK), xT.dot(dV), dX);
  }

  private Tensor backSingle(Tensor gradOutput, int slot) {
    StepCache cache = caches.get(slot);
    Tensor x = cache.x();
    int tLen = x.length();
    gWo = gWo.add(Transpose.of(cache.yCat()).dot(gradOutput));
    Tensor dYCat = gradOutput.dot(Transpose.of(Wo));
    Tensor gradInput = Array.same(_0, List.of(tLen, d_model));
    for (int g = 0; g < numKvGroups; g++) {
      List<Integer> wDims = List.of(d_model, d_k);
      Tensor groupGk = Array.same(_0, wDims);
      Tensor groupGv = Array.same(_0, wDims);
      int hStart = g * headsPerGroup;
      int hEnd = hStart + headsPerGroup;
      for (int h = hStart; h < hEnd; h++) {
        int cStart = h * d_k;
        int cEnd = cStart + d_k;
        Tensor dYh = Tensors.vector(i -> dYCat.get(i).extract(cStart, cEnd), tLen);
        HeadGrad hg = backHead(x, cache.kvGroups().get(g), cache.heads().get(h), dYh, h, g);
        groupGk = groupGk.add(hg.dK());
        groupGv = groupGv.add(hg.dV());
        gradInput = gradInput.add(hg.dX());
      }
      gWk.set(gWk.get(g).add(groupGk), g);
      gWv.set(gWv.get(g).add(groupGv), g);
    }
    return gradInput;
  }

  private void resetGradients() {
    gWq = Array.same(_0, List.of(numHeads, d_model, d_k));
    List<Integer> kvDims = List.of(numKvGroups, d_model, d_k);
    gWk = Array.same(_0, kvDims);
    gWv = Array.same(_0, kvDims);
    gWo = Array.same(_0, List.of(numHeads * d_k, d_model));
  }

  @Override // from NetLayer
  public Tensor forward(Tensor x) {
    caches = new ArrayList<>(List.of(null));
    return outputCache = attendSingle(x, 0);
  }

  @Override // from NetLayer
  public Tensor forwardBatch(Tensor X) {
    int batchSize = X.length();
    caches = new ArrayList<>(batchSize);
    for (int b = 0; b < batchSize; b++) {
      caches.add(null);
    }
    Tensor out = Array.same(_0, List.of(batchSize, X.get(0).length(), d_model));
    for (int b = 0; b < batchSize; b++) {
      out.set(attendSingle(X.get(b), b), b);
    }
    return outputCache = out;
  }

  @Override // from NetLayer
  public Tensor back(Tensor gradOutput) {
    resetGradients();
    return backSingle(gradOutput, 0);
  }

  @Override // from NetLayer
  public Tensor backBatch(Tensor gradOutput) {
    resetGradients();
    int batchSize = gradOutput.length();
    Tensor gradInput = Array.same(_0, List.of(batchSize, gradOutput.get(0).length(), d_model));
    for (int b = 0; b < batchSize; b++) {
      gradInput.set(backSingle(gradOutput.get(b), b), b);
    }
    return gradInput;
  }

  @Override // from TrainableNetLayer
  public void initialize(RandomGenerator randomGenerator) {
    Scalar sigmaQ = Sqrt.FUNCTION.apply(RealScalar.of(2.0 / d_model));
    Distribution qDist = NormalDistribution.of(sigmaQ.zero(), sigmaQ);
    Wq = RandomVariate.of(qDist, randomGenerator, List.of(numHeads, d_model, d_k));
    List<Integer> kvDims = List.of(numKvGroups, d_model, d_k);
    Wk = RandomVariate.of(qDist, randomGenerator, kvDims);
    Wv = RandomVariate.of(qDist, randomGenerator, kvDims);
    int outFanIn = numHeads * d_k;
    Scalar sigmaOut = Sqrt.FUNCTION.apply(RealScalar.of(2.0 / outFanIn));
    Distribution outDist = NormalDistribution.of(sigmaOut.zero(), sigmaOut);
    Wo = RandomVariate.of(outDist, randomGenerator, List.of(outFanIn, d_model));
  }

  @Override // from TrainableNetLayer
  public Tensor parameters() {
    return Tensors.of(Wq, Wk, Wv, Wo);
  }

  @Override // from TrainableNetLayer
  public final Scalar reg_loss(boolean weightDecay) {
    return netRegularization.penalty(weightDecay, parameters());
  }

  @Override // from NetOptimizable
  public Tensor gradient(boolean decayInLoss) {
    Tensor regGrad = netRegularization.gradient(decayInLoss, parameters());
    return Tensors.of( //
        gWq.add(regGrad.get(0)), //
        gWk.add(regGrad.get(1)), //
        gWv.add(regGrad.get(2)), //
        gWo.add(regGrad.get(3)));
  }

  @Override // from NetOptimizable
  public void step(boolean decayInLoss, Tensor delta, Scalar eta) {
    Scalar etaNegate = eta.negate();
    Tensor regSneak = netRegularization.sneakDecay(decayInLoss, parameters());
    Wq = Wq.add(delta.get(0).add(regSneak.get(0)).multiply(etaNegate));
    Wk = Wk.add(delta.get(1).add(regSneak.get(1)).multiply(etaNegate));
    Wv = Wv.add(delta.get(2).add(regSneak.get(2)).multiply(etaNegate));
    Wo = Wo.add(delta.get(3).add(regSneak.get(3)).multiply(etaNegate));
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise( //
        "GroupedQueryAttentionLayer", d_model, numHeads, numKvGroups, d_k, causal, netRegularization);
  }
}
