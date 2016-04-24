# Porting your custom layers from Keras 0.3 to Keras 1.0

A few things have changed, but overall you should be able to port your custom layers in a matter of minutes. Here's how:

- make sure your layer inherits from `keras.engine.topology.Layer` and not `MaskedLayer`. `MaskedLayer` has been removed.
- the `build` method of the layer now receives an `input_shape` argument (instead of reading the input shape as `self.input_shape`. So convert `build(self)` to `build(self, input_shape)`. 
- Convert the `output_shape` property to a method `get_output_shape_for(self, input_shape)`. Make sure to remove the old `output_shape`.
- The layer's logic now lives in a `call` method (note: NOT `__call__`. Your layer should NOT implement a `__call__` method). Convert the layer's `get_output(self, train=False)` method to `call(self, x, mask=None)`. Make sure to remove the old `get_output` method.

### If your layer uses a different behavior at training and test time:

Keras does not rely on the boolean flag `train` anymore. Instead, put phase-specific statements inside calls to `x = K.in_train_phase(train_x, test_x)`. E.g. here's dropout (inside of the `call` method of the `Dropout` layer):
```python
return K.in_train_phase(K.dropout(x, level=self.p), x)
```

A layer that makes use of the learning phase should also set `self.uses_learning_phase = True`.

### For serialization:

The config dictionary returned by your layer's `get_config` probably included the class name as `name`. Just remove that `name` entry from `get_config`.

If your layer requires more to be instantiated than just calling it with `config` as kwargs: implement a `from_config` classmethod. For examples of complex `from_config` methods, see the `Lambda` layer or `Merge` layer.

### If you were using masking:

- implement a method `compute_mask(input_tensor, input_mask)`, which returns an `output_mask` tensor.
- make sure that your layer sets `self.supports_masking = True` in `__init__()`

### Optionally:

If you want Keras to perform input compatibility checks when the layer gets connected to inbound layers, set `self.input_specs` in `__init__` (or implement an `input_specs()` @property). It should be a list of `engine.InputSpec` instances. This is also useful if you want access to the input shape from within `call`.

### Reserved method/properties names that you should NOT override:

- \__call__
- add_input
- assert_input_compatibility
- set_input
- input
- output
- input_shape
- output_shape
- input_mask
- output_mask
- get_input_at
- get_output_at
- get_input_shape_at
- get_output_shape_at
- get_input_mask_at
- get_output_mask_at