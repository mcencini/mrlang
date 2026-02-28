classdef Zero < mrlang.linop.LinOp
    %ZERO Zero linear operator.
    %   Zero maps any input to zeros of a specified output size, and its
    %   adjoint maps any input to zeros of the specified input size.
    %
    %   Supports gpuArray: output is placed on the same device as input.
    %
    %   Example:
    %       Z = mrlang.linop.Zero([128, 1], [64, 1]);
    %       y = Z.forward(x);   % y = zeros(64, 1)
    %       x = Z.adjoint(y);   % x = zeros(128, 1)

    properties (SetAccess = private)
        ShapeIn     % Size of the input domain
        ShapeOut    % Size of the output range
        Dtype       % Data type (default: 'double')
    end

    methods
        function obj = Zero(shape_in, shape_out, options)
            %ZERO Construct a zero operator.
            %   obj = Zero(shape_in, shape_out) creates an operator that
            %   maps inputs of size shape_in to zeros of size shape_out.
            arguments
                shape_in  (1,:) { mustBePositive, mustBeInteger }
                shape_out (1,:) { mustBePositive, mustBeInteger }
                options.dtype (1,:) char = 'double'
            end
            obj.ShapeIn = shape_in;
            obj.ShapeOut = shape_out;
            obj.Dtype = options.dtype;
        end

        function y = forward(obj, x)
            y = zeros(obj.ShapeOut, 'like', x);
        end

        function y = adjoint(obj, x)
            y = zeros(obj.ShapeIn, 'like', x);
        end

        function y = normal(obj, x)
            y = zeros(obj.ShapeIn, 'like', x);
        end
    end
end
