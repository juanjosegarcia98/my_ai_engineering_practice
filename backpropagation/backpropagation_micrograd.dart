// Backpropagation.
import 'dart:math';

// Here, to explain and understand the concept of Backpropagation, we can take
// the approach present in the site aiengineeringfromscratch.com and implement
// Andrej Karpathy's micrograd (a Python library made to explain
// backpropagation inside a simple MLP). This is my reimplementation in Dart.
//
// This is the way a Neural Network learns: by computing the loss or error (the
// difference between the predicted and the expected values) and
// correcting backwards that error signal to adjust all the parameters (weights
// and biases).
// First, the network performs the forward pass or prediction
// through all the weighted sums and activations from the input (training data)
// to the output neurons. Then, it computes the loss via the Loss function
// (Mean Square Error, Cross Entropy, etc). The idea is to REDUCE that loss
// result (the error from the model) via GRADIENT DESCENT. So, you have to
// compute the derivative of the Loss function with respect to EVERY parameter
// and activation in order to know by how much the change of each one affects
// the loss function result (that's the definition of derivative).

// To achieve that, you have to consider the network as a huge function with a
// lot of nested functions as parameters. For this case, the Loss function.
// To do that derivative we use the "Chain Rule" from calculus (Here I
// strongly recommend to watch Karpathy's video, at least the first half. He is
// very clear and friendly to explain).

// After you have all the gradients for all the parameters and activations, you
// reduce every value by its gradient multiplied by a "lerning rate" (how big
// or small is the step correcting each value. At this point, that number it's
// mostly through trial and error).

/// This is the Value object, the goal is to remember the number's value, its
/// gradient (when computed), the operation that generated that value and the
/// numbers that composed that result from that operation (if its not the
/// start).
class Value {
  Value(this.data, [this.children = const {}, this.op = '']);

  /// The numeric value.
  double data;

  /// The gradient of the outermost value with respect to this value.
  double grad = 0;

  /// The function for the gradient compute. The derivative using the chain rule.
  void Function() _backward = () => null;

  /// The numbers that composed the value from a previous operation.
  final Set<Value> children;

  /// The operation computed from the children to reach that value.
  final String op;

  /// String representation.
  String toString() => "Value(data=${this.data}, grad=${this.grad})";

  /// Add operation.
  operator +(other) {
    other = other is Value ? other : Value(other);
    Value out = Value(this.data + other.data, {this, other}, '+');

    out._backward = () {
      this.grad += out.grad;
      other.grad += out.grad;
    };

    return out;
  }

  /// Product operation.
  operator *(other) {
    other = other is Value ? other : Value(other * 1.0);
    Value out = Value(this.data * other.data, {this, other}, '*');

    out._backward = () {
      this.grad += other.data * out.grad;
      other.grad += this.data * out.grad;
    };

    return out;
  }

  /// Negative sign operation.
  operator -() {
    return this * -1;
  }

  /// Substraction operation.
  operator -(other) {
    other = other is Value ? other : Value(other);
    return this + (-other);
  }

  /// The sigmoid function, for this example. Later I will implement the rest
  /// of activation functions (Tanh, ReLU, GeLU, etc).
  Value sigmoid() {
    final double x = max(-500, min(500, this.data));
    final double s = 1.0 / (1.0 + exp(-x));
    final Value out = Value(s, {this}, 'sigmoid');

    out._backward = () {
      this.grad += (s * (1 - s)) * out.grad;
    };

    return out;
  }

  /// The backward pass that computes all the gradients from the value down to
  /// the inner most values.
  void backward() {
    List<Value> topo = [];
    Set<Value> visited = {};

    void build_topo(v) {
      if (!visited.contains(v)) {
        visited.add(v);
        for (final Value child in v.children) {
          build_topo(child);
        }
        topo.add(v);
      }
    }

    build_topo(this);

    this.grad = 1.0;

    for (final Value v in topo.reversed) {
      v._backward();
    }
  }
}

/// Mean Square Error function.
Value mse_loss(Value predicted, double target) {
  Value diff = predicted - target;
  return diff * diff;
}

/// Module abstract class that implements the parameters getter and
/// zeroGrad to reset the network parameter gradients.
abstract class Module<T> {
  List<Module> _submodules = [];

  List<T> get modules => _submodules as List<T>;
  set modules(List<Module> modules) => _submodules = modules;

  List<Value> get parameters {
    List<Value> params = [];

    for (final Module module in this._submodules) {
      params.addAll(module.parameters);
    }

    return params;
  }

  void zeroGrad() {
    for (final Value parameter in this.parameters) parameter.grad = 0.0;
  }
}

/// Neuron class. It can be called to perform the forward pass.
class Neuron extends Module {
  Neuron(int nInputs) {
    final double scale = pow((2.0 / nInputs), 0.5).toDouble();
    this.weights = List<Value>.generate(
      nInputs,
      (e) => Value((Random().nextDouble() * scale) - scale),
    );
  }

  late final List<Value> weights;
  Value bias = Value(0);

  /// Once instantiated, the object can be called as a function.
  Value call(List<Value> X) {
    Value act = this.bias;
    for (int i = 0; i < weights.length; i++) {
      act += weights[i] * X[i];
    }

    return act.sigmoid();
  }

  @override
  List<Value> get parameters => [...this.weights, this.bias];
}

/// Neuron Layer.
class Layer extends Module<Neuron> {
  Layer(int nInputs, int nOutputs) {
    super.modules = List<Neuron>.generate(nOutputs, (e) => Neuron(nInputs));
  }

  List<Value> call(List<Value> X) => super.modules.map((n) => n(X)).toList();
}

/// Network object.
class Network extends Module<Layer> {
  Network(List<int> layerSizes) {
    super.modules = List<Layer>.generate(
      layerSizes.length - 1,
      (i) => Layer(layerSizes[i], layerSizes[i + 1]),
    );
  }

  List<Value> call(List<Value> X) {
    List<Value> x = X;
    for (final Layer layer in super.modules) {
      x = layer(x);
    }

    return x;
  }
}

/// Again, we use our beloved XOR problem to train the network and test the
/// concepts. Its getting closer to known libraries.
void main(List<String> args) {
  print("=" * 50);
  print("Training on XOR");
  print("=" * 50);

  List<List<double>> xor_x_data = [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
  ];
  List<double> xor_y_data = [0, 1, 1, 0];

  Network net = Network([2, 3, 1]);

  double learning_rate = 2;

  for (var i = 1; i <= 300; i++) {
    Value total_loss = Value(0);

    for (var i = 0; i < xor_y_data.length; i++) {
      List<Value> x = xor_x_data[i].map((e) => Value(e)).toList();
      List<Value> pred = net(x);
      Value loss = mse_loss(pred.first, xor_y_data[i]);
      total_loss = total_loss + loss;
    }

    net.zeroGrad();
    total_loss.backward();

    for (Value p in net.parameters) {
      p.data -= learning_rate * p.grad;
    }

    if (i % 10 == 0) {
      print("Epoch ${i} | Loss: ${total_loss.data}");
    }
  }

  print("\nXOR Results:");

  for (var i = 0; i < xor_y_data.length; i++) {
    List<Value> x = xor_x_data[i].map((e) => Value(e)).toList();
    List<Value> pred = net(x);
    int predicted_class = pred.first.data > 0.5 ? 1 : 0;
    print(
      "  ${x} -> ${pred.first.data} (rounded: ${predicted_class},"
      " expected ${xor_y_data[i].toInt()})",
    );
  }
}
