"""Every exception the Evaluation context raises, including those its ports declare."""


class EvaluationError(Exception):
    """Base of everything this context raises."""


class InvalidUnitKeyError(EvaluationError, ValueError):
    """A unit key is blank or carries surrounding whitespace."""


class InvalidTaskWindowError(EvaluationError, ValueError):
    """A window is placed at a negative position or ends at a time that is not finite."""


class InvalidTaskSplitError(EvaluationError, ValueError):
    """The sides of a task's split are empty, overlapping or not named by any corpus."""


class InvalidLabelSchemeError(EvaluationError, ValueError):
    """A label scheme's ceiling is not positive and finite."""


class InvalidOutcomeError(EvaluationError, ValueError):
    """A recorded outcome is neither zero nor one."""


class SingleClassSampleError(EvaluationError, ValueError):
    """A sample of labels for a binary task holds one outcome only, so nothing tells them apart."""


class MixedTargetKindsError(EvaluationError):
    """A candidate was asked to learn from tasks whose labels are of different kinds."""


class UnlabelledWindowError(EvaluationError, ValueError):
    """A window carries no label under its task.

    It ends at or after the moment its unit failed, so it has no remaining life left; or it is
    not the window the question is asked at, or the outcome it would be labelled with is already
    in it.
    """


class EmptyLabelSampleError(EvaluationError, ValueError):
    """A sample without a window has no mean label to start from."""


class InvalidLabelBudgetError(EvaluationError, ValueError):
    """A budget asks for no window, for a fraction of one, or for more than the pool holds."""


class InvalidTargetBinsError(EvaluationError, ValueError):
    """A stratification asks for fewer than one bin, or for more bins than there are windows."""


class InvalidLoraSpecError(EvaluationError, ValueError):
    """A low-rank update has no rank, a scale that is not positive, or names no layer."""


class InvalidAdaptationScheduleError(EvaluationError, ValueError):
    """An adaptation schedule asks for no epoch or window per batch, or for a rate not positive."""


class InvalidAdaptationPlanError(EvaluationError, ValueError):
    """A plan names weights, low-rank updates, penalties or a pooling its mode cannot take."""


class InvalidGradientBoostingSpecError(EvaluationError, ValueError):
    """A boosting run asks for no tree, a rate that is not positive, or a share outside (0, 1]."""


class InvalidClassicalRecipeError(EvaluationError, ValueError):
    """A recipe repeats a source task, or would fit a channel-bound layout over several corpora."""


class InvalidMiniRocketSpecError(EvaluationError, ValueError):
    """A set of random convolutions is too small to fill every kernel of the family."""


class InvalidRidgePenaltiesError(EvaluationError, ValueError):
    """A ridge fit names no penalty, a penalty that is not positive, or penalties out of order."""


class InvalidRidgeSpecError(EvaluationError, ValueError):
    """A ridge fit names no penalty, a penalty that is not positive, or no thread."""


class InvalidOutcomeFoldsError(EvaluationError, ValueError):
    """Folds are not numbered from zero, or one of them holds no window."""


class UnfoldableOutcomesError(EvaluationError):
    """Outcomes cannot be split into folds whose heads each see both of them."""


class InvalidPatchModelSpecError(EvaluationError, ValueError):
    """A patch model has no patch, a stride past its patch, or a width its heads cannot split."""


class InvalidPatchPlanError(EvaluationError, ValueError):
    """A patch plan sets apart static features the patch model reads as channels."""


class InvalidHeadPoolingError(EvaluationError, ValueError):
    """A pooling keeps a share of the window it cannot, or a share where it means nothing."""


class InvalidTrainingRegimeError(EvaluationError, ValueError):
    """A training regime breaks one of its invariants."""


class InvalidEncoderSettingError(EvaluationError, ValueError):
    """An encoder drops a share of its activations it cannot, or reads a grid with no steps."""


class InvalidLayerReadingError(EvaluationError, ValueError):
    """A head is to read a layer that is not one, or one layer and a combination at once."""


class UnsupportedClassicalMethodError(EvaluationError):
    """A runtime was handed a classical method it has no means of fitting."""


class InvalidScoredOutcomeError(EvaluationError, ValueError):
    """A run predicts nothing, predicts a window twice, or reports a time that is not finite."""


class InvalidWindowPredictionError(EvaluationError, ValueError):
    """A prediction or its target is not a finite number."""


class MismatchedErrorMeasureError(EvaluationError, ValueError):
    """A campaign reads its task's targets by a measure that does not apply to their kind."""


class InvalidWindowRankingError(EvaluationError, ValueError):
    """A ranking of answers holds no window, a target that is not an outcome, or one outcome."""


class InvalidAnomalyRankingError(EvaluationError, ValueError):
    """The answers of a detection run cannot be ranked for lack of an event or a normal window."""


class InvalidPairedAnomalyRankingsError(EvaluationError, ValueError):
    """Two detection runs' rankings do not pair: different units, windows or events."""


class InvalidDetectorRecipeError(EvaluationError, ValueError):
    """A detector recipe contradicts itself."""


class UnsupportedDetectorFeaturesError(EvaluationError):
    """A runtime was handed a detector reading features it cannot produce."""


class OverlappingWindowsError(EvaluationError, ValueError):
    """The windows of two units a detector reads one history over interleave in time."""


class InvalidTaughtEventsError(EvaluationError, ValueError):
    """The events a detector is taught are too few, off the fitting side, or not the count asked."""


class UnsupportedTargetKindError(EvaluationError):
    """A candidate was asked to learn a target of a kind it is not taught."""


class InvalidPairedUnitRankingsError(EvaluationError, ValueError):
    """Two candidates' rankings do not pair: other units, other windows or other outcomes."""


class InvalidKnownRankingError(EvaluationError, ValueError):
    """A known ranking asks for one level of answers, or for levels under a spread of repeats."""


class InvalidUnitErrorError(EvaluationError, ValueError):
    """A unit's error covers no window or is not a finite, non-negative sum."""


class InvalidAdaptationOutcomeError(InvalidScoredOutcomeError):
    """An adaptation reports other epochs than planned, or labels its budget did not ask for."""


class DivergedAdaptationError(EvaluationError):
    """A candidate's training loss stopped being finite, before a step was taken on it."""


class InvalidBackboneArmError(EvaluationError, ValueError):
    """An arm names penalties its mode does not solve a head with, or none where it does."""


class UnsolvableHeadError(EvaluationError):
    """A head solved in closed form was given too few windows to choose its penalty on."""


class FrozenTestSplitClosedError(EvaluationError):
    """The frozen test side was asked for in a run that is not the final one."""


class ProtocolMismatchError(EvaluationError):
    """A task carries a label scheme its protocol has no use for, or lacks one it needs."""


class MismatchedStratificationError(EvaluationError, ValueError):
    """A task's stratification does not suit the kind of its target."""


class ForeignLabelSampleError(EvaluationError):
    """A sample of labels was drawn from another task than the one it is used on."""


class LoraTargetNotFoundError(EvaluationError):
    """A low-rank update names a layer the backbone does not have."""


class TaskNotFoundError(EvaluationError):
    """No task is stored under that identity."""


class UnknownBackboneError(EvaluationError):
    """A plan names pretrained weights the runtime was not given and cannot supply."""


class UnreadablePretextError(EvaluationError):
    """A backbone was asked what it fills in and cannot say.

    It reads no cells, its stored model does not say what it hid, or a window holds a channel
    it learnt no row for.
    """


class UnjoinedHistoryError(EvaluationError):
    """A backbone reads windows joined with those before them, and this reading hands it one.

    Read a published window at a time, it would score each one cut into its bins: a reading
    that runs and means nothing.
    """


class CandidateMismatchError(EvaluationError):
    """A campaign recorded a candidate as something other than what a process supplies."""


class UnknownTaskUnitsError(EvaluationError):
    """A task was defined over units the published corpus does not name."""


class PretrainedTestUnitsError(EvaluationError):
    """A task's frozen side names units the corpus fitted its statistics on and pretrains over."""


class UnknownGroundTruthError(EvaluationError):
    """The ground truth says nothing about a window or a unit the task reads labels for."""


class UnreadableFittedCandidateError(EvaluationError):
    """The bytes an artifact holds are not a fitted candidate this context wrote."""


class CandidateNotRetainableError(EvaluationError):
    """A run was asked to keep the candidate it fitted, in a process with nowhere to keep it."""


class UnreadableTaskCorpusError(EvaluationError):
    """A published corpus is not one this context can read."""


class UnreadableGroundTruthError(EvaluationError):
    """The file the ground truth of a corpus is published in is missing or not what it claims."""


class InvalidComputeBudgetError(EvaluationError, ValueError):
    """A compute budget asks for no epoch, no window per batch, or a negative floor of steps."""


class InvalidCandidateMethodError(EvaluationError, ValueError):
    """A method leaves a parameter unnamed or blank, or names one of them twice."""


class InvalidCampaignCandidateError(EvaluationError, ValueError):
    """A candidate declares a compute budget its kind does not share, or lacks one it must."""


class InvalidCampaignDesignError(EvaluationError, ValueError):
    """A design repeats a coordinate, names a candidate it does not hold, or leaves no control."""


class InvalidCellResultError(EvaluationError, ValueError):
    """A cell's result scores no unit, or reports a time that is not finite and not negative."""


class PredictionsNotKeptError(EvaluationError):
    """A cell recorded without its answers was asked for a measure read from them."""


class UnknownCandidateError(EvaluationError):
    """A campaign was asked about a candidate its design does not name."""


class UnknownCampaignCellError(EvaluationError):
    """A result was recorded against a cell the campaign's grid does not hold."""


class CampaignCellAlreadyRecordedError(EvaluationError):
    """A cell of the grid was recorded twice; a repeat is another seed, not another attempt."""


class CampaignClosedError(EvaluationError):
    """A campaign that has already finished was asked to record another cell."""


class CampaignChangedElsewhereError(EvaluationError):
    """Another process changed the campaign between this one reading it and writing it back."""


class IncompleteCampaignError(EvaluationError):
    """A campaign was asked to finish while cells of its grid had not run."""


class CampaignNotCompletedError(EvaluationError):
    """A verdict was asked of a campaign that has not finished."""


class CampaignNotFoundError(EvaluationError):
    """No campaign is stored under that identity."""


class InvalidPairedUnitErrorsError(EvaluationError, ValueError):
    pass


class InvalidBootstrapIntervalError(EvaluationError, ValueError):
    pass


class InvalidPairedUnitBootstrapError(EvaluationError, ValueError):
    pass


class InvalidPairedDifferenceError(EvaluationError, ValueError):
    pass


class InvalidPracticalFloorError(EvaluationError, ValueError):
    pass


class InvalidFamilyCorrectionError(EvaluationError, ValueError):
    """A family correction is set at no level, given no comparison, or a p-value out of range."""


class InvalidErrorOverRepeatsError(EvaluationError, ValueError):
    """An error over repeats has no repeat, or a figure that is not finite and non-negative."""


class InvalidTwoLevelBootstrapError(EvaluationError, ValueError):
    """A two-level bootstrap is given no repeat to resample, no resample, or no level."""


class InvalidUncertaintyDecompositionError(EvaluationError, ValueError):
    """A decomposition's intervals are stated at different levels, or a share is not one."""


class InvalidStudentTError(EvaluationError, ValueError):
    """A t distribution's degrees are out of range, or it is asked for no number or no share."""


class InvalidCrossedUnitsError(EvaluationError, ValueError):
    """Crossed units hold a blank name, no member or cell, one twice, or a cell without sums."""


class InvalidCrossedGroupReadingError(EvaluationError, ValueError):
    """A group's reading holds a blank name, a unit twice, or a log ratio that is not finite."""


class InvalidCrossedUnitBootstrapError(EvaluationError, ValueError):
    """A crossed bootstrap's settings are out of range, or its groups leave no spread to read."""


class InvalidCrossedUnitReadingError(EvaluationError, ValueError):
    """A crossed reading holds a figure out of range, or is asked for a level outside (0, 1)."""


class InvalidCrossedUnitRulesError(EvaluationError, ValueError):
    """Crossed-unit rules state a level or a least gain out of range, or judge an empty row."""


class InvalidRemainingLifeMetricsError(EvaluationError, ValueError):
    pass


class InvalidComparisonRulesError(EvaluationError, ValueError):
    pass


class InvalidCampaignOrderError(EvaluationError, ValueError):
    """An order names no cell, a cell twice, a cell of another task, or cells of both pools."""


class CampaignOrderRejectedError(EvaluationError):
    """An order is run on other code than it names, or answered with cells it never held."""


class InvalidOrderLaneError(EvaluationError, ValueError):
    """A lane of an order names no count, an index outside the count, or cannot be read."""


class InvalidCampaignOrderResultError(EvaluationError, ValueError):
    """A result of an order answers no cell, answers one twice, or names no commit."""


class UnreadableCampaignDocumentError(EvaluationError):
    """What a reference holds is not the order or the result of an order it was read as."""


class InvalidInnerHoldoutError(EvaluationError, ValueError):
    """An inner holdout keeps no unit to fit on, or holds out none to score."""


class InvalidCandidateVariantError(EvaluationError, ValueError):
    """A variant's name is not a candidate and its knobs, or names a knob twice or none at all."""


class UnknownKnobError(EvaluationError, ValueError):
    """A variant turns a knob its method does not have, or sets it to what it cannot take."""


class InvalidTunedChoiceError(EvaluationError, ValueError):
    """A tuned choice names a variant of another candidate, or the design cannot hold it."""


class SelectionNotReadableError(EvaluationError):
    """A campaign cannot choose a variant: it is not a finished selection, or holds none."""


class TunedChoiceMismatchError(EvaluationError):
    """A design names a variant its selection campaign, read by its rule, did not choose."""


class SelectionHasNoVerdictError(EvaluationError):
    """A selection was asked for a verdict, which a choice among variants does not have."""


class InvalidCampaignVerdictError(EvaluationError, ValueError):
    """A verdict compares the control against itself, or one pairing twice."""


class UnexportableCandidateError(EvaluationError):
    pass


class UnreadableInferenceGraphError(EvaluationError):
    pass


class InferenceGraphDivergedError(EvaluationError):
    pass


class InvalidCampaignOverviewError(EvaluationError, ValueError):
    """An overview of a campaign counts more cells than its grid holds, or too few to be done."""


class InvalidPairedReadingError(EvaluationError, ValueError):
    """A paired reading has a figure that is not finite, or a negative standard error."""


class InvalidPretrainingSpreadError(EvaluationError, ValueError):
    """A spread between pretrainings is read from no pair, or holds a figure out of range."""


class InvalidDetectionThresholdError(EvaluationError, ValueError):
    """A detection threshold is negative or not finite, or names no pretraining on a side."""


class InvalidRateChoiceError(EvaluationError, ValueError):
    """A choice of rate repeats a rate, or holds a figure that is not finite."""
