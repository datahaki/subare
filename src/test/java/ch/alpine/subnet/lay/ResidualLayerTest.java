// code by jph
package ch.alpine.subnet.lay;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.List;

import org.junit.jupiter.api.Test;

import ch.alpine.subnet.lay.lin.LinearLayer;
import ch.alpine.subnet.lay.sca.ElementwiseLayers;
import ch.alpine.subnet.mod.NetModel;
import ch.alpine.subnet.mod.NetModels;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.chq.DeterminateTensorQ;

class ResidualLayerTest {
  @Test
  void testInitialize() {
    NetLayer ll = new LinearLayer(2, 2);
    ResidualLayer residualLayer = new ResidualLayer(ll);
    NetLayers.initialize(residualLayer);
    Tensor y = residualLayer.forward(Tensors.vector(10, 10));
    DeterminateTensorQ.require(y);
  }

  @Test
  void testNested() {
    NetModel netModel = NetModels.softmax_argMax( //
        new ResidualLayer(NetChains.linear(ElementwiseLayers.GELU, 2, 7, 3)));
    NetLayer netLayer = netModel.netLayer();
    NetLayers.initialize(netLayer);
    List<TrainableNetLayer> list = NetLayers.trainableLayers(netLayer).toList();
    assertEquals(list.size(), 2);
  }
}
