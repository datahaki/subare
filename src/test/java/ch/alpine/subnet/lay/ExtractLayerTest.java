// code by jph
package ch.alpine.subnet.lay;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.List;

import org.junit.jupiter.api.Test;

import ch.alpine.subnet.lay.red.ExtractLayer;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.ArrayQ;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.mat.HilbertMatrix;

class ExtractLayerTest {
  @Test
  void test() {
    ExtractLayer extractLayer = new ExtractLayer(9);
    Tensor x = HilbertMatrix.of(10, 16);
    Tensor y = extractLayer.forward(x);
    assertEquals(Dimensions.of(y), List.of(16));
    Tensor back = extractLayer.back(y);
    ArrayQ.require(back);
  }

  @Test
  void testBatch() {
    ExtractLayer extractLayer = new ExtractLayer(9);
    Tensor X = Tensors.of(HilbertMatrix.of(10, 16), HilbertMatrix.of(10, 16));
    Tensor Y = extractLayer.forwardBatch(X);
    assertEquals(Dimensions.of(Y), List.of(2, 16));
    Tensor backBatch = extractLayer.backBatch(Y);
    ArrayQ.require(backBatch);
  }
}
