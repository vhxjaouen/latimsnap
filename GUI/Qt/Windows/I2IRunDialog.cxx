#include "I2IRunDialog.h"
#include "ui_I2IRunDialog.h"

#include "ImageToImageModel.h"
#include "GlobalUIModel.h"
#include "IRISApplication.h"
#include "MainImageWindow.h"
#include "PreferencesDialog.h"
#include "SNAPQtCommon.h"
#include "GenericImageData.h"
#include "ImageWrapperBase.h"
#include "DeepLearningSegmentationModel.h"

#include <QTimer>
#include <QMessageBox>
#include <QComboBox>
#include <QStandardPaths>
#include <QDir>
#include <QFileInfo>
#include <QLabel>
#include <QPushButton>

I2IRunDialog::I2IRunDialog(ImageToImageModel *i2iModel, GlobalUIModel *parentModel, QWidget *parent)
  : QWidget(parent), ui(new Ui::I2IRunDialog), m_Model(i2iModel), m_ParentModel(parentModel)
{
  ui->setupUi(this);

  m_PollTimer = new QTimer(this);
  m_PollTimer->setInterval(400);
  connect(m_PollTimer, &QTimer::timeout, this, &I2IRunDialog::onPoll);

  // Read-only status refresh; server lifecycle is owned by the
  // Preferences > Deep Learning page.
  m_ServerStatusTimer = new QTimer(this);
  m_ServerStatusTimer->setInterval(1000);
  connect(m_ServerStatusTimer, &QTimer::timeout, this, &I2IRunDialog::RefreshServerStatus);
  connect(ui->btnServerManage, &QPushButton::clicked, this, &I2IRunDialog::on_btnServerManage_clicked);

  connect(ui->inModel, &QComboBox::currentIndexChanged,
          this, &I2IRunDialog::RefreshAxisState);

  m_ServerStatusTimer->start();
  SetBusy(false);
}

I2IRunDialog::~I2IRunDialog()
{
  m_PollTimer->stop();
  if(m_ServerStatusTimer)
    m_ServerStatusTimer->stop();
  delete ui;
}

void
I2IRunDialog::Refresh()
{
  PopulateLayers();
  PopulateModels();
  RefreshAxisState();
  RefreshServerStatus();
}

DeepLearningSegmentationModel *
I2IRunDialog::GetDLSModel() const
{
  return m_ParentModel ? m_ParentModel->GetDeepLearningSegmentationModel() : nullptr;
}

QString
I2IRunDialog::GetDefaultVEnvPath() const
{
  // Shared venv with the segmentation server (reuses torch etc.)
  return QStandardPaths::writableLocation(QStandardPaths::AppDataLocation) + "/dls_venv";
}

QString
I2IRunDialog::GetVEnvPython() const
{
  auto *dls = GetDLSModel();
  if(!dls)
    return QString();
  auto *props = dls->GetServerProperties();
  QString venv = props ? QString::fromStdString(props->GetLocalPythonVEnvPath())
                       : GetDefaultVEnvPath();
  if(venv.isEmpty())
    venv = GetDefaultVEnvPath();
#if defined(Q_OS_WIN)
  return QDir(venv).filePath("Scripts/python.exe");
#else
  return QDir(venv).filePath("bin/python");
#endif
}

bool
I2IRunDialog::IsActiveServerI2I() const
{
  auto *props = GetDLSModel() ? GetDLSModel()->GetServerProperties() : nullptr;
  return props && props->GetTaskType() == DeepLearningServerPropertiesModel::TASK_IMAGE_TO_IMAGE;
}

bool
I2IRunDialog::IsRemoteServer() const
{
  auto *dls = GetDLSModel();
  auto *props = dls ? dls->GetServerProperties() : nullptr;
  return props && props->GetRemoteConnection();
}

void
I2IRunDialog::on_btnServerManage_clicked()
{
  MainImageWindow *winmain = findParentWidget<MainImageWindow>(this);
  if(!winmain)
    return;
  winmain->GetPreferencesDialog()->ShowDialog();
  winmain->GetPreferencesDialog()->GoToPage(PreferencesDialog::DeepLearningServer);
}

void
I2IRunDialog::RefreshServerStatus()
{
  auto *dls = GetDLSModel();
  if(!dls)
    {
    ui->lblServerStatus->setText("Server: deep-learning server model unavailable");
    return;
    }

  auto *props = dls->GetServerProperties();
  if(!props)
    {
    ui->lblServerStatus->setText(
        "Server: no deep-learning server configured. Use 'Manage servers ...'.");
    return;
    }

  if(!IsActiveServerI2I())
    {
    ui->lblServerStatus->setText(
        QString("Server: the active server is a %1 server, not an Image-to-Image "
                "server. Select an Image-to-Image server in 'Manage servers ...'.")
            .arg(props->GetTaskType() == DeepLearningServerPropertiesModel::TASK_SEGMENTATION
                     ? "segmentation" : "unknown-task"));
    return;
    }

  if(IsRemoteServer())
    {
    // A remote GPU host: nothing to start or install here. Without an SSH
    // tunnel the app talks to it directly; with one, the tunnel has to be up
    // (the Deep Learning panel owns it), so say so instead of failing silently.
    const QString url = QString::fromStdString(dls->GetServerDisplayURL());
    const bool want_tunnel = props->GetUseSSHTunnel();
    const QString proxy = QString::fromStdString(dls->GetProxyURL());
    if(want_tunnel && proxy.isEmpty())
      ui->lblServerStatus->setText(
          QString("Server: %1 [remote, SSH] - open the tunnel in 'Manage servers ...' "
                  "(Reconnect)").arg(url));
    else if(want_tunnel)
      ui->lblServerStatus->setText(
          QString("Server: %1 [remote, SSH] via tunnel %2").arg(url, proxy));
    else
      ui->lblServerStatus->setText(QString("Server: %1 [remote]").arg(url));
    return;
    }

  const bool running = dls->IsLocalServerRunning();
  const int port = dls->GetLocalServerPort();
  const bool have_venv = QFileInfo::exists(GetVEnvPython());

  if(running && port > 0)
    ui->lblServerStatus->setText(
        QString("Server: running on 127.0.0.1:%1").arg(port));
  else if(!have_venv)
    ui->lblServerStatus->setText(
        "Server: not set up. Set it up in 'Manage servers ...'.");
  else
    ui->lblServerStatus->setText(
        "Server: stopped. Start it in 'Manage servers ...'.");

  // Re-fetch the model list when the local server comes up.
  if(running && !m_WasLocalServerRunning)
    PopulateModels();
  m_WasLocalServerRunning = running;
}

void
I2IRunDialog::PopulateLayers()
{
  ui->inLayer->clear();
  auto *driver = m_ParentModel->GetDriver();
  if(!driver || !driver->IsMainImageLoaded())
    return;

  auto *gid = driver->GetCurrentImageData();
  ImageWrapperBase *main = gid->GetMain();
  if(!main)
    return;
  ui->inLayer->addItem(QString::fromStdString(main->GetNickname()),
                       static_cast<unsigned long long>(main->GetUniqueId()));

  // Then overlays
  for(auto it = gid->GetLayers(OVERLAY_ROLE); !it.IsAtEnd(); ++it)
    {
    ImageWrapperBase *ov = it.GetLayer();
    ui->inLayer->addItem(QString::fromStdString(ov->GetNickname()),
                         static_cast<unsigned long long>(ov->GetUniqueId()));
    }

  if(ui->inLayer->count())
    ui->inLayer->setCurrentIndex(0);
}

void
I2IRunDialog::PopulateModels()
{
  ui->inModel->clear();
  std::vector<std::string> ids, names;
  if(m_Model->FetchAvailableModels(ids, names))
    {
    for(size_t i = 0; i < ids.size(); i++)
      {
      QString label = QString::fromStdString(names[i]);
      if(label.isEmpty())
        label = QString::fromStdString(ids[i]);
      ui->inModel->addItem(label, QString::fromStdString(ids[i]));
      }
    }
  else
    {
    ui->inModel->addItem("(model list unavailable - is the server connected?)");
    }

  if(ui->inModel->count())
    ui->inModel->setCurrentIndex(0);
}

void
I2IRunDialog::RefreshAxisState()
{
  // Only 2D models support choosing the applying axis (server infers dim).
  bool enabled = false;
  if(ui->inModel->currentData().isValid())
    {
    QString id = ui->inModel->currentData().toString();
    enabled = m_Model->IsModel2D(id.toStdString());
    }
  ui->lblAxis->setEnabled(enabled);
  ui->axisWidget->setEnabled(enabled);
  ui->lblFusion->setEnabled(enabled);
  ui->inFusion->setEnabled(enabled);
  // Default to axial-only when axis selection becomes (or is) available.
  if(enabled)
    {
    ui->chkAxial->setChecked(true);
    ui->chkSagittal->setChecked(false);
    ui->chkFrontal->setChecked(false);
    }
}

std::string
I2IRunDialog::GetSelectedAxis() const
{
  QStringList parts;
  if(ui->chkAxial->isChecked())
    parts << "axial";
  if(ui->chkSagittal->isChecked())
    parts << "sagittal";
  if(ui->chkFrontal->isChecked())
    parts << "frontal";
  return parts.join(",").toStdString();
}

std::string
I2IRunDialog::GetSelectedFusion() const
{
  // Average (default) / Median / Fourier burst (FBA). Empty means "average".
  switch(ui->inFusion->currentIndex())
    {
    case 1: return "median";
    case 2: return "fba";
    default: return "average";
    }
}

void
I2IRunDialog::on_btnRefreshModels_clicked()
{
  PopulateModels();
  RefreshAxisState();
}

void
I2IRunDialog::SetBusy(bool busy)
{
  ui->btnRun->setEnabled(!busy);
  ui->inLayer->setEnabled(!busy);
  ui->inModel->setEnabled(!busy);
  if(busy == false)
    m_PollTimer->stop();
}

void
I2IRunDialog::on_btnRun_clicked()
{
  auto *dls = GetDLSModel();

  if(!IsActiveServerI2I())
    {
    ShowError("The active deep-learning server is not an Image-to-Image server.\n\n"
              "Select an Image-to-Image server in Preferences > Deep Learning, "
              "then try again.");
    return;
    }

  if(dls && IsRemoteServer())
    {
    // Remote GPU host: the SSH tunnel is owned by the Deep Learning panel,
    // so if one is configured but not open, send the user there rather than
    // failing with a mysterious network error.
    auto *rp = dls->GetServerProperties();
    if(rp && rp->GetUseSSHTunnel() && dls->GetProxyURL().empty())
      {
      ShowError("The SSH tunnel to the remote Image-to-Image server is not open.\n\n"
                "Open Preferences > Deep Learning, press 'Reconnect', then return "
                "here and press Run again.");
      return;
      }
    }
  else if(dls && !dls->IsLocalServerRunning())
    {
    if(!QFileInfo::exists(GetVEnvPython()))
      {
      ShowError("The Image-to-Image server is not installed yet.\n\n"
                "Set it up in Preferences > Deep Learning ('Set up Python "
                "packages ...'), then try again.");
      return;
      }
    ShowError("The local Image-to-Image server is not running.\n\n"
              "Start it in Preferences > Deep Learning, then try again.");
    return;
    }

  if(ui->inLayer->currentData().isNull() || ui->inModel->currentData().isNull())
    {
    ShowError("Please select a source image and a model.");
    return;
    }

  // Resolve the selected layer
  unsigned long layerId = ui->inLayer->currentData().toULongLong();
  ImageWrapperBase *layer =
      m_ParentModel->GetDriver()->GetCurrentImageData()->FindLayer(layerId, false,
                                                                   MAIN_ROLE | OVERLAY_ROLE);
  if(!layer)
    {
    ShowError("Selected source image is no longer available.");
    return;
    }

  m_ActiveModelId = ui->inModel->currentData().toString();
  m_Model->SetSourceImage(layer);

  // Only send an explicit axis for 2D models; the server rejects an axis for a
  // 3D model (HTTP 400), so leaving it empty lets the server use its default.
  std::string axis, fusion;
  if(m_Model->IsModel2D(m_ActiveModelId.toStdString()))
    {
    axis = GetSelectedAxis();
    fusion = GetSelectedFusion();
    if(axis.empty())
      axis = "axial";   // at least one plane must be selected for 2D models
    }

  std::string error;
  if(!m_Model->StartTransfer(m_ActiveModelId.toStdString(), axis, fusion, error))
    {
    ShowError(QString::fromStdString(error));
    return;
    }

  ui->progressTransfer->setValue(0);
  SetBusy(true);
  ui->statusLabel->setText(QString::fromStdString(m_Model->GetStatusMessage()));
  m_PollTimer->start();
}

void
I2IRunDialog::onPoll()
{
  int result = m_Model->PollTransfer();

  if(result == ImageToImageModel::POLL_NETWORK_ERROR)
    {
    m_PollTimer->stop();
    SetBusy(false);
    ui->statusLabel->setText(QString::fromStdString(m_Model->GetStatusMessage()));
    ShowError("Network error while communicating with the server:\n"
              + QString::fromStdString(m_Model->GetStatusMessage()));
    m_Model->Reset();
    return;
    }

  if(result == ImageToImageModel::POLL_ERROR)
    {
    m_PollTimer->stop();
    SetBusy(false);
    ui->statusLabel->setText(QString::fromStdString(m_Model->GetStatusMessage()));
    ShowError(QString::fromStdString(m_Model->GetStatusMessage()));
    m_Model->Reset();
    return;
    }

  if(result == ImageToImageModel::POLL_DONE)
    {
    m_PollTimer->stop();
    ui->progressTransfer->setValue(100);
    ui->statusLabel->setText("Fetching result...");

    std::string error;
    if(m_Model->FetchResult(error))
      {
      ui->statusLabel->setText("Result added as a new overlay image.");
      QMessageBox::information(this, "Image-to-Image",
                               "The transferred image was added as a new "
                               "overlay layer. You can save it from the layer "
                               "context menu.");
      }
    else
      {
      ui->statusLabel->setText("Failed to fetch result: " + QString::fromStdString(error));
      ShowError(QString::fromStdString(error));
      }
    m_Model->Reset();
    SetBusy(false);
    return;
    }

  // POLL_RUNNING - update progress from the model
  ui->progressTransfer->setValue((int)(m_Model->GetTransferProgress() * 100.0));
  ui->statusLabel->setText(QString::fromStdString(m_Model->GetStatusMessage()));
}

void
I2IRunDialog::ShowError(const QString &message)
{
  QMessageBox::warning(this, "Image-to-Image", message);
}
