classdef Masking < mrlang.linop.LinOp
    %MASKING Binary mask operator.
    %   Masking implements M(x) = mask .* x where mask is a logical or
    %   binary array. Since the mask is real and binary, the adjoint is
    %   the same operation: M'(x) = mask .* x.
    %
    %   Supports gpuArray inputs transparently.
    %
    %   Example:
    %       mask = rand(128, 1) > 0.5;
    %       M = mrlang.linop.Masking(mask);
    %       y = M.forward(x);  % y = mask .* x

    properties (SetAccess = private)
        Mask    % Binary mask (logical or numeric)
    end

    methods
        function obj = Masking(mask)
            %MASKING Construct a binary mask operator.
            %   obj = Masking(mask) creates M such that M(x) = mask .* x.
            obj.Mask = mask;
        end

        function y = forward(obj, x)
            y = obj.Mask .* x;
        end

        function y = adjoint(obj, x)
            y = obj.Mask .* x;
        end

        function y = normal(obj, x)
            y = obj.Mask .* x;
        end
    end
end
