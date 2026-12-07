from collections.abc import Callable
from copy import deepcopy
from logging import getLogger
from textwrap import indent

from jinja2 import Environment

# scikit-learn
from sklearn.tree import DecisionTreeClassifier as DecisionTreeClassifierClass

# sklearn-porter
from sklearn_porter import enums as enum
from sklearn_porter import exceptions as exception
from sklearn_porter.estimator.EstimatorApiABC import EstimatorApiABC
from sklearn_porter.estimator.EstimatorBase import EstimatorBase
from sklearn_porter.utils import (
    dump_model_data,
    get_class_fractions,
    get_labels,
    get_leaf_values,
    get_output_classes,
    get_tree_data,
    has_infinite_thresholds,
    has_missing_go_to_left,
    missing_name,
    with_infinity,
)

L = getLogger(__name__)


class DecisionTreeBranches:
    """
    The nested if/else statements of a single tree (template `combined`),
    shared by the estimators which port trees (e.g. the
    `RandomForestRegressor`); the subclasses create the leaves.
    """

    def _create_branch(
        self,
        tpls: Environment,
        language: enum.Language,
        converter: Callable[[object], str],
        left_nodes: list,
        right_nodes: list,
        threshold: list,
        value: list,
        features: list,
        missing_go_to_left: list,
        node: int,
        depth: int,
    ):
        """
        The ported single tree as function or method.

        Parameters
        ----------
        tpls : Environment
            All relevant templates.
        language
            The required language.
        converter
            The number converter.
        left_nodes : list
            The left children of the splits.
        right_nodes : list
            The right children of the splits.
        threshold : list
            The decision thresholds of the splits.
        value : list
            The values of the leaves.
        features : list
            The feature indices of the splits.
        missing_go_to_left : list
            Whether samples with missing values (NaN) go to the left child.
        node : int
            The current node, a split `i` or a leaf `-i - 1`.
        depth : int
            The tree depth.

        Returns
        -------
        A single branch of the tree.
        """
        out = ''
        out_indent = tpls.get_template('indent').render()
        # A tree with a single leaf has a split whose children are both
        # this leaf (see `get_tree_data()`):
        if node >= 0 and left_nodes[node] == right_nodes[node]:
            node = left_nodes[node]
        if node >= 0:
            out += '\n'
            val_a = f'features[{features[node]}]'
            if language is enum.Language.PHP:
                val_a = '$' + val_a
            val_b = converter(threshold[node])
            # Missing values (NaN) go to the right child by default, because
            # all comparisons with NaN are false:
            if missing_go_to_left[node]:
                val_isnan = tpls.get_template('isnan').render(a=val_a)
                val_b = f'{val_b} || {val_isnan}'
            tpl_if = tpls.get_template('if')
            out_if = tpl_if.render(a=val_a, op='<=', b=val_b)
            out_if = indent(out_if, depth * out_indent)
            out += out_if

            out += self._create_branch(
                tpls,
                language,
                converter,
                left_nodes,
                right_nodes,
                threshold,
                value,
                features,
                missing_go_to_left,
                left_nodes[node],
                depth + 1,
            )

            out += '\n'
            out_else = tpls.get_template('else').render()
            out_else = indent(out_else, depth * out_indent)
            out += out_else

            out += self._create_branch(
                tpls,
                language,
                converter,
                left_nodes,
                right_nodes,
                threshold,
                value,
                features,
                missing_go_to_left,
                right_nodes[node],
                depth + 1,
            )

            out += '\n'
            out_endif = tpls.get_template('endif').render()
            out_endif = indent(out_endif, depth * out_indent)
            out += out_endif
        else:
            out += self._create_leaf(
                tpls, language, converter, value[-node - 1], depth
            )
        return out

    def _create_leaf(
        self,
        tpls: Environment,
        language: enum.Language,
        converter: Callable[[object], str],
        value: list,
        depth: int,
    ) -> str:
        """The assignments of a single leaf."""
        raise NotImplementedError


class DecisionTreeClassifier(
    DecisionTreeBranches, EstimatorBase, EstimatorApiABC
):
    """Extract model data and port a DecisionTreeClassifier classifier."""

    SKLEARN_URL = 'sklearn.tree.DecisionTreeClassifier.html'

    DEFAULT_LANGUAGE = enum.Language.JAVA
    DEFAULT_TEMPLATE = enum.Template.ATTACHED
    DEFAULT_METHOD = enum.Method.PREDICT

    SUPPORT = {
        enum.Language.C: {
            enum.Template.ATTACHED: enum.ALL_METHODS,
            enum.Template.COMBINED: enum.ALL_METHODS,
            enum.Template.EXPORTED: enum.ALL_METHODS,
        },
        enum.Language.CS: {
            enum.Template.ATTACHED: enum.ALL_METHODS,
            enum.Template.COMBINED: enum.ALL_METHODS,
            enum.Template.EXPORTED: enum.ALL_METHODS,
        },
        enum.Language.GO: {
            enum.Template.ATTACHED: enum.ALL_METHODS,
            enum.Template.COMBINED: enum.ALL_METHODS,
            enum.Template.EXPORTED: enum.ALL_METHODS,
        },
        enum.Language.JAVA: {
            enum.Template.ATTACHED: enum.ALL_METHODS,
            enum.Template.COMBINED: enum.ALL_METHODS,
            enum.Template.EXPORTED: enum.ALL_METHODS,
        },
        enum.Language.JS: {
            enum.Template.ATTACHED: enum.ALL_METHODS,
            enum.Template.COMBINED: enum.ALL_METHODS,
            enum.Template.EXPORTED: enum.ALL_METHODS,
        },
        enum.Language.PHP: {
            enum.Template.ATTACHED: enum.ALL_METHODS,
            enum.Template.COMBINED: enum.ALL_METHODS,
            enum.Template.EXPORTED: enum.ALL_METHODS,
        },
        enum.Language.RUBY: {
            enum.Template.ATTACHED: enum.ALL_METHODS,
            enum.Template.COMBINED: enum.ALL_METHODS,
            enum.Template.EXPORTED: enum.ALL_METHODS,
        },
    }

    # The key of the model data with the content of the leaves:
    LEAF_DATA = 'classes'

    def __init__(self, estimator: DecisionTreeClassifierClass):
        super().__init__(estimator)
        est = estimator  # alias

        # Is the estimator fitted?
        try:
            est.tree_
        except AttributeError:
            raise exception.NotFittedEstimatorError(
                self.estimator_name
            ) from None

        # Extract and save meta information:
        output_classes = get_output_classes(est)
        # The labels of the classes, which the ported classifier returns:
        labels, label_kind = get_labels(est)
        self.meta_info = dict(
            n_features=est.n_features_in_,
            # The class fractions (or probabilities) of all outputs are
            # concatenated, `output_classes` defines their segments:
            n_classes=sum(output_classes),
            n_outputs=len(output_classes),
            output_classes=output_classes,
            is_multi_output=len(output_classes) > 1,
            labels=labels,
            label_kind=label_kind,
        )
        L.debug('Meta info: %s', self.meta_info)

        # Extract and save model data, the splits and the class fractions
        # of the leaves (see `get_tree_data()`). Samples with missing values
        # (NaN) go to the left child if `missing_go_to_left` is 1, otherwise
        # to the right child:
        self.model_data = get_tree_data(
            est.tree_, get_class_fractions(est.tree_), 'classes'
        )
        L.debug('Model data: %s', self.model_data)

    def port(
        self,
        language: enum.Language,
        template: enum.Template,
        class_name: str,
        converter: Callable[[object], str],
        to_json: bool = False,
    ) -> str | tuple[str, str]:
        """
        Port an estimator.

        Parameters
        ----------
        language : Language
            The required language.
        template : Template
            The required template.
        class_name : str
            Change the default class name which will be used in the generated
            output. By default the class name of the passed estimator will be
            used, e.g. `DecisionTreeClassifier`.
        converter : Callable
            Change the default converter of all floating numbers from the model
            data. By default a simple string cast `str(value)` will be used.
        to_json : bool (default: False)
            Return the result as JSON string.

        Returns
        -------
        out_class : str
            The ported estimator.
        """
        # Placeholders:
        plas = deepcopy(self.placeholders)  # alias
        plas.update(
            dict(
                class_name=class_name,
                to_json=to_json,
            )
        )
        plas.update(self.meta_info)
        plas.update(
            has_missing_go_to_left=has_missing_go_to_left(self.model_data),
            has_infinite_thresholds=has_infinite_thresholds(self.model_data),
        )

        # Templates:
        tpls = self._load_templates(language.value.KEY)

        # Trees fitted on data with missing values (NaN) can have infinite
        # thresholds, which are written as literals of the language:
        converter = with_infinity(converter, tpls.get_template('inf').render())

        # Make 'exported' variant:
        if template == enum.Template.EXPORTED:
            tpl_class = tpls.get_template('exported.class')
            out_class = tpl_class.render(**plas)
            model_data = dump_model_data(self.model_data)
            return out_class, model_data

        # Make 'atatched' or 'combined' variant:
        # Pick templates:
        tpl_int = tpls.get_template('int').render()
        tpl_double = tpls.get_template('double').render()
        tpl_arr_1 = tpls.get_template('arr[]')

        # Make contents:
        lefts_val = list(map(str, self.model_data['lefts']))
        lefts_str = tpl_arr_1.render(
            type=tpl_int,
            name='lefts',
            values=', '.join(lefts_val),
            n=len(lefts_val),
        )

        rights_val = list(map(str, self.model_data['rights']))
        rights_str = tpl_arr_1.render(
            type=tpl_int,
            name='rights',
            values=', '.join(rights_val),
            n=len(rights_val),
        )

        thresholds_val = list(map(converter, self.model_data['thresholds']))
        thresholds_str = tpl_arr_1.render(
            type=tpl_double,
            name='thresholds',
            values=', '.join(thresholds_val),
            n=len(thresholds_val),
        )

        indices_val = list(map(str, self.model_data['indices']))
        indices_str = tpl_arr_1.render(
            type=tpl_int,
            name='indices',
            values=', '.join(indices_val),
            n=len(indices_val),
        )

        classes_val = list(map(converter, self.model_data['classes']))
        classes_str = tpl_arr_1.render(
            type=tpl_double,
            name='classes',
            values=', '.join(classes_val),
            n=len(classes_val),
        )

        missing_val = list(map(str, self.model_data['missing_go_to_left']))
        missing_str = tpl_arr_1.render(
            type=tpl_int,
            name=missing_name(language),
            values=', '.join(missing_val),
            n=len(missing_val),
        )

        plas.update(
            dict(
                lefts=lefts_str,
                rights=rights_str,
                thresholds=thresholds_str,
                indices=indices_str,
                missing_go_to_left=missing_str,
                classes=classes_str,
            )
        )

        # Make 'attached' variant:
        if template == enum.Template.ATTACHED:
            tpl_class = tpls.get_template('attached.class')
            out_class = tpl_class.render(**plas)
            return out_class

        # Make 'combined' variant:
        if template == enum.Template.COMBINED:
            tpl_class = tpls.get_template('combined.class')
            out_tree = self._create_tree(tpls, language, converter)
            plas.update(dict(tree=out_tree))
            out_class = tpl_class.render(**plas)
            return out_class

    def _create_tree(
        self,
        tpls: Environment,
        language: enum.Language,
        converter: Callable[[object], str],
    ):
        """
        Build a decision tree.

        Parameters
        ----------
        tpls : Environment
            All relevant templates.
        language : str
            The required language.
        converter : Callable[[object], str]
            The number converter.

        Returns
        -------
        A tree of a DecisionTreeClassifier.
        """
        n_indents = (
            1
            if language
            in {
                enum.Language.CS,
                enum.Language.JAVA,
                enum.Language.JS,
                enum.Language.PHP,
                enum.Language.RUBY,
            }
            else 0
        )
        return self._create_branch(
            tpls,
            language,
            converter,
            self.model_data['lefts'],
            self.model_data['rights'],
            self.model_data['thresholds'],
            get_leaf_values(self.model_data, self.LEAF_DATA),
            self.model_data['indices'],
            self.model_data['missing_go_to_left'],
            0,
            n_indents,
        )

    def _create_leaf(
        self,
        tpls: Environment,
        language: enum.Language,
        converter: Callable[[object], str],
        value: list,
        depth: int,
    ):
        """
        The assignments of a single leaf.

        Parameters
        ----------
        tpls : Environment
            All relevant templates.
        language
            The required language.
        converter
            The number converter.
        value : list
            The class fractions of the leaf.
        depth : list
            The tree depth.

        Returns
        -------
        The assignments of the class fractions of a single leaf.
        """
        out_indent = tpls.get_template('indent').render()
        clazzes = []
        tpl = 'classes[{0}] = {1}'
        if language is enum.Language.PHP:
            tpl = '$' + tpl
        tpl = indent(tpl, depth * out_indent)

        for i, rate in enumerate(value):
            if rate > 0:
                clazz = tpl.format(i, converter(rate))
                clazz = '\n' + clazz
                clazzes.append(clazz)

        out_join = tpls.get_template('join').render()
        return out_join.join(clazzes) + out_join
