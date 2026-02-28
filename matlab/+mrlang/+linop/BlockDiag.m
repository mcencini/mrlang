classdef BlockDiag < mrlang.linop.LinOp
    %BLOCKDIAG Block diagonal operator.
    %   BlockDiag represents diag(A1, A2, ...) where each operator acts
    %   independently on its own block of the input/output:
    %       y = [A1(x1); A2(x2); ...]
    %       x = [A1'(y1); A2'(y2); ...]
    %
    %   The input and output are split/concatenated along the specified
    %   dimension according to the provided split sizes.
    %
    %   Supports gpuArray inputs transparently.
    %
    %   Example:
    %       B = mrlang.linop.BlockDiag({A1, A2}, 'splits', [64, 64]);
    %       y = B.forward(x);

    properties (SetAccess = private)
        Ops     % Cell array of linear operators
        Splits  % Split sizes along the stacking dimension
        Dim     % Split/concatenation dimension
    end

    methods
        function obj = BlockDiag(ops, options)
            %BLOCKDIAG Construct a block diagonal operator.
            %   obj = BlockDiag({A1, A2, ...}, 'splits', s) creates a block
            %   diagonal operator with input split sizes s along dim (default 1).
            arguments
                ops (1,:) cell
                options.splits (1,:) { mustBePositive, mustBeInteger } = []
                options.dim (1,1) { mustBePositive, mustBeInteger } = 1
            end
            obj.Ops = ops;
            obj.Splits = options.splits;
            obj.Dim = options.dim;
        end

        function y = forward(obj, x)
            splits = obj.getSplits(x);
            parts = cell(1, numel(obj.Ops));
            idx = 0;
            for k = 1:numel(obj.Ops)
                xk = obj.sliceAlongDim(x, obj.Dim, idx+1, idx+splits(k));
                parts{k} = obj.Ops{k}.forward(xk);
                idx = idx + splits(k);
            end
            y = cat(obj.Dim, parts{:});
        end

        function y = adjoint(obj, x)
            splits = obj.getOutputSplits(x);
            parts = cell(1, numel(obj.Ops));
            idx = 0;
            for k = 1:numel(obj.Ops)
                yk = obj.sliceAlongDim(x, obj.Dim, idx+1, idx+splits(k));
                parts{k} = obj.Ops{k}.adjoint(yk);
                idx = idx + splits(k);
            end
            y = cat(obj.Dim, parts{:});
        end
    end

    methods (Access = private)
        function s = getSplits(obj, x)
            if ~isempty(obj.Splits)
                s = obj.Splits;
            else
                total = size(x, obj.Dim);
                n = numel(obj.Ops);
                s = repmat(floor(total / n), 1, n);
                s(end) = total - sum(s(1:end-1));
            end
        end

        function s = getOutputSplits(obj, x)
            % For adjoint, split the output (y) similarly.
            total = size(x, obj.Dim);
            n = numel(obj.Ops);
            s = repmat(floor(total / n), 1, n);
            s(end) = total - sum(s(1:end-1));
        end

        function s = sliceAlongDim(~, x, dim, lo, hi)
            idx = repmat({':'}, 1, max(ndims(x), dim));
            idx{dim} = lo:hi;
            s = x(idx{:});
        end
    end
end
