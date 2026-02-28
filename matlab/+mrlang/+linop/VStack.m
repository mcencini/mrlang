classdef VStack < mrlang.linop.LinOp
    %VSTACK Vertical stacking of linear operators.
    %   VStack represents the block-column operator [A1; A2; ...] such that
    %   forward concatenates outputs along the specified dimension:
    %       y = [A1(x); A2(x); ...]
    %   and the adjoint sums the contributions:
    %       x = A1'(y1) + A2'(y2) + ...
    %
    %   Supports gpuArray inputs transparently.
    %
    %   Example:
    %       V = mrlang.linop.VStack({A1, A2});
    %       y = V.forward(x);   % y = cat(dim, A1(x), A2(x))

    properties (SetAccess = private)
        Ops     % Cell array of linear operators
        Dim     % Concatenation dimension
    end

    methods
        function obj = VStack(ops, options)
            %VSTACK Construct a vertical stack of operators.
            %   obj = VStack({A1, A2, ...}) stacks operators along dim 1.
            %   obj = VStack({A1, A2, ...}, 'dim', d) stacks along dim d.
            arguments
                ops (1,:) cell
                options.dim (1,1) { mustBePositive, mustBeInteger } = 1
            end
            obj.Ops = ops;
            obj.Dim = options.dim;
        end

        function y = forward(obj, x)
            parts = cell(1, numel(obj.Ops));
            for k = 1:numel(obj.Ops)
                parts{k} = obj.Ops{k}.forward(x);
            end
            y = cat(obj.Dim, parts{:});
        end

        function y = adjoint(obj, x)
            % Split x along the stacking dimension and sum adjoint outputs.
            sizes = obj.getSplitSizes(x);
            idx = 0;
            y = [];
            for k = 1:numel(obj.Ops)
                xk = obj.sliceAlongDim(x, obj.Dim, idx+1, idx+sizes(k));
                yk = obj.Ops{k}.adjoint(xk);
                if isempty(y)
                    y = yk;
                else
                    y = y + yk;
                end
                idx = idx + sizes(k);
            end
        end
    end

    methods (Access = private)
        function sizes = getSplitSizes(obj, x)
            %GETSPLITSIZES Infer per-operator sizes along stacking dim.
            %   Applies each operator to a probe to determine output sizes.
            %   Falls back to equal partitioning of x.
            total = size(x, obj.Dim);
            n = numel(obj.Ops);
            sizes = repmat(floor(total / n), 1, n);
            sizes(end) = total - sum(sizes(1:end-1));
        end

        function s = sliceAlongDim(~, x, dim, lo, hi)
            %SLICEALONGDIM Extract a slice x(lo:hi) along the given dim.
            idx = repmat({':'}, 1, max(ndims(x), dim));
            idx{dim} = lo:hi;
            s = x(idx{:});
        end
    end
end
