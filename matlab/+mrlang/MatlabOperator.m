classdef MatlabOperator < mrlang.linop.LinOp
    %MATLABOPERATOR Wrap MATLAB function handles as a LinOp.
    %   MatlabOperator wraps user-provided function handles for forward
    %   and adjoint operations into a LinOp, enabling use within the
    %   mrlang operator algebra and solver framework.
    %
    %   This is the low-performance wrapper for custom MATLAB functions
    %   (analogous to PythonOperator on the Python side). Use this when
    %   you need to embed an arbitrary MATLAB routine as a linear operator.
    %
    %   Supports gpuArray data if the provided function handles do.
    %
    %   Example:
    %       fwd = @(x) fft(x);
    %       adj = @(x) ifft(x);
    %       A = mrlang.MatlabOperator(fwd, adj);
    %       y = A.forward(x);
    %       x_hat = A.adjoint(y);
    %
    %       % With optional normal operator for efficiency:
    %       nrm = @(x) x;  % e.g. for unitary operators
    %       A = mrlang.MatlabOperator(fwd, adj, 'normal', nrm);

    properties (SetAccess = private)
        ForwardFcn  % Function handle for forward operation
        AdjointFcn  % Function handle for adjoint operation
        NormalFcn   % Function handle for normal operation (optional)
    end

    methods
        function obj = MatlabOperator(forward_fcn, adjoint_fcn, options)
            %MATLABOPERATOR Construct a LinOp from function handles.
            %   obj = MatlabOperator(fwd, adj) wraps forward and adjoint handles.
            %   obj = MatlabOperator(fwd, adj, 'normal', nrm) also provides a
            %   custom normal operator A'*A for efficiency.
            arguments
                forward_fcn function_handle
                adjoint_fcn function_handle
                options.normal function_handle = function_handle.empty
            end
            obj.ForwardFcn = forward_fcn;
            obj.AdjointFcn = adjoint_fcn;
            obj.NormalFcn = options.normal;
        end

        function y = forward(obj, x)
            y = obj.ForwardFcn(x);
        end

        function y = adjoint(obj, x)
            y = obj.AdjointFcn(x);
        end

        function y = normal(obj, x)
            if ~isempty(obj.NormalFcn)
                y = obj.NormalFcn(x);
            else
                y = normal@mrlang.linop.LinOp(obj, x);
            end
        end
    end
end
