#include "RegistrationDialog.h"
#include "ui_RegistrationDialog.h"

#include <QMenu>
#include <QVBoxLayout>
#include <QMessageBox>
#include "QtComboBoxCoupling.h"
#include "QtCheckBoxCoupling.h"
#include "QtLineEditCoupling.h"
#include "QtDoubleSpinBoxCoupling.h"
#include "QtSliderCoupling.h"
#include "QtAbstractButtonCoupling.h"
#include "QtPagedWidgetCoupling.h"
#include "QtWidgetArrayCoupling.h"
#include "QtSpinBoxCoupling.h"
#include "RegistrationModel.h"
#include "QtWidgetActivator.h"
#include "QtCursorOverride.h"
#include "LoadTransformationDialog.h"
#include "SimpleFileDialogWithHistory.h"
#include "ProcessEventsITKCommand.h"
#include "OptimizationProgressRenderer.h"
#include "QtVTKRenderWindowBox.h"

Q_DECLARE_METATYPE(RegistrationModel::Transformation)
Q_DECLARE_METATYPE(RegistrationModel::SimilarityMetric)

RegistrationDialog::RegistrationDialog(QWidget *parent) :
  SNAPComponent(parent),
  ui(new Ui::RegistrationDialog)
{
  ui->setupUi(this);  

  // Set up a menu
  QMenu *menuMatch = new QMenu(this);
  menuMatch->addAction(ui->actionImage_Centers);
  menuMatch->addAction(ui->actionCenters_of_Mass);
  menuMatch->addAction(ui->actionMoments_of_Inertia);
  ui->btnMatchCenters->setMenu(menuMatch);
}

RegistrationDialog::~RegistrationDialog()
{
  delete ui;
}



void RegistrationDialog::SetModel(RegistrationModel *model)
{
  m_Model = model;

  // Handling the transition from free rotation to registration is too complex to
  // do through flags and activation. Instead we have a dedicated slot for this
  connectITK(m_Model->GetFreeRotationModeModel(), ValueChangedEvent(),
             SLOT(onFreeRotationModeChange(const EventBucket &)));

  // Couple top page to registration/rotation mode
  std::map<bool, QWidget *> free_rotation_page_map;
  free_rotation_page_map[false] = ui->pgRegistration;
  free_rotation_page_map[true] = ui->pgRotation;
  makePagedWidgetCoupling(ui->stackFreeRotationMode, m_Model->GetFreeRotationModeModel(),
                          free_rotation_page_map);

  makeCoupling((QComboBox *)ui->inMovingLayer,m_Model->GetMovingLayerModel());

  // Manual page couplings
  makeCoupling((QAbstractButton *) ui->btnInteractiveTool, m_Model->GetInteractiveToolModel());

  makeArrayCoupling(ui->inRotX, ui->inRotY, ui->inRotZ,
                    m_Model->GetEulerAnglesModel());

  makeArrayCoupling(ui->inRotXSlider, ui->inRotYSlider, ui->inRotZSlider,
                    m_Model->GetEulerAnglesModel());

  makeArrayCoupling(ui->inTranX, ui->inTranY, ui->inTranZ,
                    m_Model->GetTranslationModel());

  makeArrayCoupling(ui->inTranXSlider, ui->inTranYSlider, ui->inTranZSlider,
                    m_Model->GetTranslationModel());

  makeArrayCoupling(ui->inScaleX, ui->inScaleY, ui->inScaleZ,
                    m_Model->GetScalingModel());

  makeArrayCoupling((QAbstractButton *) ui->btnFlipX, (QAbstractButton *) ui->btnFlipY, (QAbstractButton *) ui->btnFlipZ,
                    m_Model->GetFlipModel());

  makeArrayCoupling(ui->inScaleXSlider, ui->inScaleYSlider, ui->inScaleZSlider,
                    m_Model->GetLogScalingModel());

  // Automatic page couplings
  ui->inTransformation->addItem(tr("Rigid"), QVariant(RegistrationModel::RIGID));
  ui->inTransformation->addItem(tr("Affine"), QVariant(RegistrationModel::AFFINE));
  ui->inTransformation->addItem(tr("Greedy Deformable"), QVariant(RegistrationModel::DEFORMABLE));
  makeCoupling(ui->inTransformation, m_Model->GetTransformationModel());

  ui->inSimilarityMetric->addItem(tr("Mutual information"), QVariant(RegistrationModel::NMI));
  ui->inSimilarityMetric->addItem(tr("Cross-correlation"), QVariant(RegistrationModel::NCC));
  ui->inSimilarityMetric->addItem(tr("Intensity difference"), QVariant(RegistrationModel::SSD));
  makeCoupling(ui->inSimilarityMetric, m_Model->GetSimilarityMetricModel());
  makeCoupling(ui->inUseMask, m_Model->GetUseSegmentationAsMaskModel());

  makeCoupling(ui->inCoarseLevel, m_Model->GetCoarsestResolutionLevelModel());
  makeCoupling(ui->inFineLevel, m_Model->GetFinestResolutionLevelModel());

  // Deformable settings couplings
  makeCoupling(ui->inDeformIter, m_Model->GetDeformationIterationsModel());
  makeCoupling(ui->inSigmaPre, m_Model->GetDeformationSigmaPreModel());
  makeCoupling(ui->inSigmaPost, m_Model->GetDeformationSigmaPostModel());
  ui->inSigmaUnits->addItem(tr("voxels"), QVariant(RegistrationModel::VOXEL_UNITS));
  ui->inSigmaUnits->addItem(tr("mm"), QVariant(RegistrationModel::PHYSICAL_UNITS));
  makeCoupling(ui->inSigmaUnits, m_Model->GetDeformationSigmaUnitsModel());
  makeCoupling(ui->inEpsilon, m_Model->GetDeformationEpsilonModel());
  makeCoupling(ui->inSvMode, m_Model->GetDeformationStationaryVelocityModel());
  makeCoupling(ui->inLiveWarp, m_Model->GetLiveWarpDisplayModel());
  makeCoupling(ui->inShowGrid, m_Model->GetShowDeformationGridModel());

  // Enable/disable the deformable settings block based on the active
  // transformation model
  connectITK(m_Model->GetTransformationModel(), ValueChangedEvent(),
             SLOT(onTransformationChange(const EventBucket &)));
  this->onTransformationChange(EventBucket());

  activateOnFlag(ui->inMovingLayer, m_Model,
                 RegistrationModel::UIF_MOVING_SELECTION_AVAILABLE);
  activateOnFlag(ui->pgManual, m_Model,
                 RegistrationModel::UIF_MOVING_SELECTED);
  activateOnFlag(ui->pgAuto, m_Model,
                 RegistrationModel::UIF_MOVING_SELECTED);
  // activateOnAllFlags(ui->grpMovingImage, m_Model,
  //                    RegistrationModel::UIF_MOVING_SELECTED, RegistrationModel::UIF_REGISTRATION_MODE,
  //                    QtWidgetActivator::HideInactive);

  // This command just updates the GUI after each iteration - causing the images to
  // jitter over different iterations
  ProcessEventsITKCommand::Pointer cmdProcEvents = ProcessEventsITKCommand::New();
  m_Model->SetIterationCommand(cmdProcEvents);

}

void RegistrationDialog::on_pushButton_clicked()
{
  m_Model->SetCenterOfRotationToCursor();
}

void RegistrationDialog::on_pushButton_2_clicked()
{
  m_Model->ResetTransformToIdentity();
}

void RegistrationDialog::on_btnRunRegistration_clicked()
{
  // Create the render panels based on the number of iterations
  int coarsest = m_Model->GetCoarsestResolutionLevel();
  int finest = m_Model->GetFinestResolutionLevel();
  int n_levels = 1 + (coarsest - finest);
  assert(n_levels > 0);

  // Delete all existing render boxes
  QList<QWidget *> bx = ui->grpPlots->findChildren<QWidget*>(QString(), Qt::FindDirectChildrenOnly);
  foreach (QWidget *w, bx)
    delete w;

  // Turn on the wait cursor
  QtCursorOverride cursor(Qt::WaitCursor);

  // Update the user interface
  QCoreApplication::processEvents();

  // Vector of renderers - so they don't disappear
  m_PlotRenderers.clear();
  m_PlotRenderers.resize(n_levels);

  // Background color
  QPalette pMain = ui->pgAuto->palette(), pScroll = ui->scrollPlots->palette();
  pScroll.setBrush(QPalette::Window, pMain.window());
  ui->scrollPlots->setVisible(false);
  ui->scrollPlots->setPalette(pScroll);
  ui->scrollAreaWidgetContents->setPalette(pScroll);

  // Vector of box widgets
  for(int k = 0; k < n_levels; k++)
    {
    // Create a new VTK box
    QtVTKRenderWindowBox *plot = new QtVTKRenderWindowBox(ui->grpPlots);
    m_PlotRenderers[k] = OptimizationProgressRenderer::New();
    m_PlotRenderers[k]->SetModel(m_Model);
    m_PlotRenderers[k]->SetPyramidLevel(k);
    m_PlotRenderers[k]->SetPyramidZoom(1 << (coarsest - k));
    plot->SetRenderer(m_PlotRenderers[k]);
    plot->setMinimumHeight(76);
    plot->setMaximumHeight(76);

    ui->grpPlots->layout()->addWidget(plot);
    }

  // Add a spacer so that the plots behave well
  QVBoxLayout* lo = dynamic_cast<QVBoxLayout *>(ui->grpPlots->layout());
  lo->addStretch(1.0);

  ui->scrollPlots->setVisible(true);

  m_Model->RunAutoRegistration();

  // Refresh the state of warp-related buttons (a deformation field may now exist)
  this->onTransformationChange(EventBucket());
}

int RegistrationDialog::GetTransformFormat(QString &format)
{
  if(format == "ITK Transform Files")
    return RegistrationModel::FORMAT_ITK;
  else if(format == "Convert3D Transform Files")
    return RegistrationModel::FORMAT_C3D;
  else
    return RegistrationModel::FORMAT_ITK;
}

void RegistrationDialog::on_btnLoad_clicked()
{
  // Ask for a filename
  LoadTransformationDialog::QueryResult result =
      LoadTransformationDialog::showDialog(this, m_Model->GetParent());

  RegistrationModel::TransformFormat format =
      (RegistrationModel::TransformFormat) this->GetTransformFormat(result.activeFormat);


  // Open
  if(result.filename.length())
    {
    try
      {
      std::string utf = to_utf8(result.filename);
      m_Model->LoadTransform(utf.c_str(), format, result.compose, result.inverse);
      }
    catch(std::exception &exc)
      {
        ReportNonLethalException(
          this, exc, tr("Transform IO Error"), tr("Failed to load transform file"));
      }
    }
}

void RegistrationDialog::on_btnSave_clicked()
{
  // Ask for a filename
  SimpleFileDialogWithHistory::QueryResult result = SimpleFileDialogWithHistory::showSaveDialog(
    this,
    m_Model->GetParent(),
    tr("Save Transform - LaTIM-SNAP"),
    tr("Transform File"),
    "AffineTransform",
    tr("ITK Transform Files (%1);; Convert3D Transform Files (%2)").arg("*.txt", "*.mat"),
    true);

  RegistrationModel::TransformFormat format =
      (RegistrationModel::TransformFormat) this->GetTransformFormat(result.activeFormat);

  // Save
  if(result.filename.length())
    {
    try
      {
      std::string utf = to_utf8(result.filename);
      m_Model->SaveTransform(utf.c_str(), format);
      }
    catch(std::exception &exc)
      {
        ReportNonLethalException(
          this, exc, tr("Transform IO Error"), tr("Failed to save transform file"));
      }
    }
}

void RegistrationDialog::on_btnSaveWarp_clicked()
{
  // Ask for a filename
  SimpleFileDialogWithHistory::QueryResult result = SimpleFileDialogWithHistory::showSaveDialog(
    this,
    m_Model->GetParent(),
    tr("Save Warp Field - LaTIM-SNAP"),
    tr("Warp File"),
    "GreedyWarp",
    tr("NIfTI Image File (%1)").arg("*.nii *.nii.gz"),
    true);

  if(result.filename.length())
    {
    try
      {
      std::string utf = to_utf8(result.filename);
      m_Model->SaveWarp(utf.c_str());
      }
    catch(std::exception &exc)
      {
        ReportNonLethalException(
          this, exc, tr("Warp IO Error"), tr("Failed to save warp field file"));
      }
    }
}

void RegistrationDialog::on_btnDeformHelp_clicked()
{
  QMessageBox::information(this, tr("Deformable registration parameters"),
    tr("<html><head/><body><p>Greedy deformable registration matches the "
       "moving image to the main (fixed) image by computing a deformation "
       "field in the fixed image space. It first runs an affine registration "
       "as initialization, then refines it with the deformable (warp) model.</p>"
       "<p><b>Iterations/level</b> - Number of greedy iterations performed at "
       "each &quot;multi-resolution level&quot; level. More iterations give a "
       "better fit but take longer. The number of levels is controlled by the "
       "Multi-resolution schedule above.</p>"
       "<p><b>Gradient &sigma;</b> - Smoothing applied to the metric gradient "
       "at each iteration. Larger values give smoother deformation fields.</p>"
       "<p><b>Warp &sigma;</b> - Smoothing applied to the deformation field "
       "after each iteration. Larger values dampen the deformation.</p>"
       "<p><b>&sigma; units</b> - Voxels scale with the image resolution; mm "
       "are physical units independent of the image spacing.</p>"
       "<p><b>Step &epsilon;</b> - Time step for the greedy update. Larger "
       "values speed up registration but may produce non-diffeomorphic "
       "deformations. Typical range 0.25 - 0.5.</p>"
       "<p><b>Stationary velocity (diffeomorphic)</b> - Uses the stationary "
       "velocity (Log-Demons) model instead of the classic greedy update, "
       "producing better-behaved Jacobians.</p>"
       "<p><b>Warp moving image live</b> - Composes the computed displacement "
       "field with the affine transform so the moving image warps live in all "
       "slice views.</p>"
       "<p><b>Show deformation grid</b> - Adds the displacement field as an "
       "image layer displayed as a deformation grid overlay.</p>"
       "<p>Hover over any control for a short explanation.</p>"
       "<p><i>Similarity metric, mask and multi-resolution schedule apply to "
       "both the affine and deformable stages. NMI is not recommended for "
       "deformable registration.</i></p></body></html>"));
}

void RegistrationDialog::on_buttonBox_clicked(QAbstractButton *button)
{
  // Tell the model the dialog is closing
  m_Model->OnDialogClosed();

  // The only button is close
  emit wizardFinished();
}

void RegistrationDialog::on_tabAutoManual_currentChanged(int index)
{
  // Activate the interactive tool when the user switches to the manual page
  if(ui->tabAutoManual->currentWidget() == ui->pgManual)
    m_Model->GetInteractiveToolModel()->SetValue(true);
}

#include <QDialog>
#include <QFormLayout>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QDialogButtonBox>

void RegistrationDialog::on_btnReslice_clicked()
{
  // Prompt the user for the kind of reslicing to do
  QDialog *dialog = new QDialog(this);
  dialog->setObjectName("dlgResliceOptions");
  QFormLayout *lo = new QFormLayout();

  dialog->setWindowTitle(tr("Reslicing Options - LaTIM-SNAP"));

  // Set up interpolation options
  QComboBox *cbInterp = new QComboBox(dialog);
  cbInterp->addItem(tr("Nearest Neighbor"), QVariant(NEAREST_NEIGHBOR));
  cbInterp->addItem(tr("Linear"), QVariant(TRILINEAR));
  cbInterp->setCurrentIndex(1);
  lo->addRow(tr("&Interpolation:"), cbInterp);

  // Set up background value (currently unimplemented)
  /*
  QDoubleSpinBox *inBkValue = new QDoubleSpinBox(dialog);
  inBkValue->setValue(0.0);
  inBkValue->setToolTip(
        "Intensity value that will be assigned to voxels that are "
        "outside of the image domain.");
  lo->addRow("&Background intensity:", inBkValue);
  */

  QLabel *label = new QLabel;
  label->setText(tr("The resliced image will be created as an addtional\n"
                 "image layer. You can save the resliced image using\n"
                 "the context menu."));
  lo->addRow(label);

  QDialogButtonBox *bbox =
      new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
  connect(bbox, SIGNAL(accepted()), dialog, SLOT(accept()));
  connect(bbox, SIGNAL(rejected()), dialog, SLOT(reject()));
  lo->addRow(bbox);

  dialog->setLayout(lo);


  // Get the selected values
  if(dialog->exec() == QDialog::Accepted)
    {
    bool is_linear = (cbInterp->currentData() == TRILINEAR);
    m_Model->ResliceMovingImage(is_linear ? TRILINEAR : NEAREST_NEIGHBOR);
    }

  delete dialog;
}

void RegistrationDialog::on_actionImage_Centers_triggered()
{
  m_Model->MatchImageCenters();
}

void RegistrationDialog::on_actionCenters_of_Mass_triggered()
{
  // Turn on the wait cursor
  QtCursorOverride cursor(Qt::WaitCursor);
  m_Model->MatchByMoments(1);
}

void RegistrationDialog::on_actionMoments_of_Inertia_triggered()
{
  // Turn on the wait cursor
  QtCursorOverride cursor(Qt::WaitCursor);
  m_Model->MatchByMoments(2);
  }

void RegistrationDialog::onFreeRotationModeChange(const EventBucket &)
{
  std::cout << "ROTATION MODE CHANGE" << std::endl;
  if(m_Model->GetFreeRotationMode())
    {
    ui->tabAutoManual->setTabEnabled(ui->tabAutoManual->indexOf(ui->pgAuto), false);
    ui->grpMovingImage->setVisible(false);
    ui->grpScaling->setVisible(false);
    ui->btnMatchCenters->setVisible(false);
    }
  else
    {
    ui->tabAutoManual->setTabEnabled(ui->tabAutoManual->indexOf(ui->pgAuto), true);
    ui->grpMovingImage->setVisible(true);
    ui->grpScaling->setVisible(true);
    ui->btnMatchCenters->setVisible(true);
    }
}

void RegistrationDialog::onTransformationChange(const EventBucket &)
{
  bool deformable = m_Model && m_Model->GetTransformation() == RegistrationModel::DEFORMABLE;
  if(ui->inDeformableGroup)
    ui->inDeformableGroup->setEnabled(deformable);
  if(ui->btnSaveWarp)
    ui->btnSaveWarp->setEnabled(m_Model && m_Model->HasDeformationField());
}
