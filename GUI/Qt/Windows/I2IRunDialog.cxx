#include "I2IRunDialog.h"
#include "DeepLearningServerEditor.h"
#include "ui_I2IRunDialog.h"

#include "ImageToImageModel.h"
#include "GlobalUIModel.h"
#include "IRISApplication.h"
#include "GenericImageData.h"
#include "ImageWrapperBase.h"
#include "DeepLearningSegmentationModel.h"

#include <QTimer>
#include <QMessageBox>
#include <QComboBox>
#include <QSignalBlocker>
#include <QLineEdit>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonArray>
#include <QUrl>
#include <QVBoxLayout>
#include <QPushButton>
#include <QVariant>
#include <QStandardPaths>
#include <QProcess>
#include <QDir>
#include <QFileInfo>
#include <QPlainTextEdit>
#include <QDialogButtonBox>
#include <QVBoxLayout>
#include <QLabel>
#include <QCoreApplication>
#include <functional>
#include <memory>

I2IRunDialog::I2IRunDialog(ImageToImageModel *i2iModel, GlobalUIModel *parentModel, QWidget *parent)
  : QDialog(parent), ui(new Ui::I2IRunDialog), m_Model(i2iModel), m_ParentModel(parentModel)
{
  ui->setupUi(this);

  m_PollTimer = new QTimer(this);
  m_PollTimer->setInterval(400);
  connect(m_PollTimer, &QTimer::timeout, this, &I2IRunDialog::onPoll);

  // Local-server status refresh
  m_ServerStatusTimer = new QTimer(this);
  m_ServerStatusTimer->setInterval(1000);
  connect(m_ServerStatusTimer, &QTimer::timeout, this, &I2IRunDialog::RefreshServerStatus);
  connect(ui->btnServerStart, &QPushButton::clicked, this, &I2IRunDialog::on_btnServerStart_clicked);
  connect(ui->btnServerStop, &QPushButton::clicked, this, &I2IRunDialog::on_btnServerStop_clicked);
  connect(ui->btnServerSetup, &QPushButton::clicked, this, &I2IRunDialog::on_btnServerSetup_clicked);

  // Make sure this dialog always uses an Image-to-Image server (never the
  // segmentation one), then show its status.
  EnsureI2IServerSelected();
  PopulateServers();
  connect(ui->inServer, QOverload<int>::of(&QComboBox::currentIndexChanged),
          this, &I2IRunDialog::onServerSelectionChanged);
  RefreshServerStatus();
  m_ServerStatusTimer->start();

  PopulateLayers();
  PopulateModels();
  connect(ui->inModel, &QComboBox::currentIndexChanged,
          this, &I2IRunDialog::RefreshAxisState);
  RefreshAxisState();
  SetBusy(false);
}

I2IRunDialog::~I2IRunDialog()
{
  m_PollTimer->stop();
  if(m_ServerStatusTimer)
    m_ServerStatusTimer->stop();
  delete ui;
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
I2IRunDialog::EnsureI2IServerSelected()
{
  auto *dls = GetDLSModel();
  if(!dls)
    return false;

  // Keep whatever server the user already selected, as long as it is an
  // Image-to-Image one - it may well be a REMOTE GPU host. Only create a local
  // entry when no I2I server is configured at all.
  auto *props = dls->GetServerProperties();
  if(props && props->GetTaskType() == DeepLearningServerPropertiesModel::TASK_IMAGE_TO_IMAGE)
    {
    PopulateServers();
    return true;
    }

  dls->FindOrAddLocalServer(
      DeepLearningServerPropertiesModel::TASK_IMAGE_TO_IMAGE,
      GetDefaultVEnvPath().toStdString());
  PopulateServers();
  return true;
}

int
I2IRunDialog::GetServerCount() const
{
  auto *dls = GetDLSModel();
  if(!dls || !dls->GetServerModel())
    return 0;
  int cur = -1;
  DeepLearningSegmentationModel::ServerDomain dom;
  if(!dls->GetServerModel()->GetValueAndDomain(cur, &dom))
    return 0;
  int n = 0;
  for(auto it = dom.begin(); it != dom.end(); ++it, ++n)
    ;
  return n;
}

bool
I2IRunDialog::IsRemoteServer() const
{
  auto *dls = GetDLSModel();
  auto *props = dls ? dls->GetServerProperties() : nullptr;
  return props && props->GetRemoteConnection();
}

void
I2IRunDialog::PopulateServers()
{
  auto *dls = GetDLSModel();
  if(!dls || !dls->GetServerModel())
    return;

  QSignalBlocker blocker(ui->inServer);
  ui->inServer->clear();

  DeepLearningSegmentationModel::ServerDomain dom;
  int current = -1;
  if(!dls->GetServerModel()->GetValueAndDomain(current, &dom))
    return;
  int idx = 0;
  for(auto it = dom.begin(); it != dom.end(); ++it, ++idx)
    {
    auto *props = it->GetPointer();
    if(!props || props->GetTaskType() != DeepLearningServerPropertiesModel::TASK_IMAGE_TO_IMAGE)
      continue;
    QString name = QString::fromStdString(props->GetNickname());
    if(name.isEmpty())
      name = QString::fromStdString(props->GetDisplayName());
    QString kind;
    if(props->GetRemoteConnection())
      kind = props->GetUseSSHTunnel() ? "remote, SSH" : "remote";
    else
      kind = "this computer";
    ui->inServer->addItem(QString("%1  [%2]").arg(name, kind), idx);
    if(idx == current)
      ui->inServer->setCurrentIndex(ui->inServer->count() - 1);
    }

  if(ui->inServer->count() == 0)
    ui->inServer->addItem("(no Image-to-Image server configured - click 'Servers ...')");

  // Show the URL the selected entry resolves to, so it is never a mystery what
  // Run will talk to (and it stays editable).
  auto *sp = dls->GetServerProperties();
  QString stored = sp ? QString::fromStdString(sp->GetFullURL()) : QString();
  if(!dls->GetProxyURL().empty())
    stored = QString::fromStdString(dls->GetProxyURL());
  if(!stored.isEmpty())
    ui->inServerUrl->setText(stored);          // remembered across dialog openings
  else
    ui->inServerUrl->setText("http://127.0.0.1:" +
                             QString::number(dls->GetLocalServerPort() > 0
                                                 ? dls->GetLocalServerPort()
                                                 : 8912));
}

void
I2IRunDialog::on_btnServerTest_clicked()
{
  QString url = ui->inServerUrl->text().trimmed();
  if(url.isEmpty())
    {
    ShowError("Enter the server URL, e.g. http://127.0.0.1:8912");
    return;
    }
  if(!url.contains("://"))
    url.prepend("http://");
  while(url.endsWith("/"))
    url.chop(1);
  ui->inServerUrl->setText(url);

  ui->btnServerTest->setEnabled(false);
  ui->lblServerStatus->setText(QString("Server: contacting %1 ...").arg(url));

  auto *nam = new QNetworkAccessManager(this);
  QNetworkRequest req(QUrl(url + "/status"));
  req.setTransferTimeout(8000);
  auto *reply = nam->get(req);
  connect(reply, &QNetworkReply::finished, this, [this, reply, url, nam] {
    ui->btnServerTest->setEnabled(true);
    reply->deleteLater();
    nam->deleteLater();
    if(reply->error() != QNetworkReply::NoError)
      {
      m_UrlStatus = QString("Server: cannot reach %1 - %2").arg(url, reply->errorString());
      ui->lblServerStatus->setText(m_UrlStatus);
      return;
      }
    QJsonDocument doc = QJsonDocument::fromJson(reply->readAll());
    QJsonArray models = doc.object().value("models").toArray();
    QStringList ids;
    for(const auto &m : models)
      ids << m.toObject().value("id").toString();
    if(ids.isEmpty())
      {
      m_UrlStatus = QString("Server: %1 is reachable but lists no models").arg(url);
      ui->lblServerStatus->setText(m_UrlStatus);
      return;
      }
    // Point the transfer at exactly this URL (no server entry required) and
    // remember it on the current entry so it is there next time.
    m_Model->SetServerUrlOverride(url.toStdString());
    auto *dls = GetDLSModel();
    auto *sp = dls ? dls->GetServerProperties() : nullptr;
    if(sp && QString::fromStdString(sp->GetFullURL()) != url)
      {
      sp->SetFullURL(url.toStdString());
      dls->UpdateServerProperties(sp, false);
      }
    m_UrlStatus = QString("Server: %1 - %2 models (%3)").arg(url)
                      .arg(ids.size()).arg(ids.join(", "));
    ui->lblServerStatus->setText(m_UrlStatus);
    PopulateModels();
  });
}

void
I2IRunDialog::onServerSelectionChanged(int)
{
  auto *dls = GetDLSModel();
  if(!dls)
    return;
  QVariant data = ui->inServer->currentData();
  if(!data.isValid())
    return;
  dls->SetServer(data.toInt());
  dls->SetIsActive(true);
  m_UrlStatus.clear();
  RefreshServerStatus();
  PopulateModels();
  QTimer::singleShot(1500, this, [this] { PopulateModels(); RefreshServerStatus(); });
}

void
I2IRunDialog::on_btnServerManage_clicked()
{
  auto *dls = GetDLSModel();
  if(!dls)
    return;
  auto *props = dls->GetServerProperties();
  if(!props)
    {
    // No I2I entry yet: create one (selected immediately), then edit it.
    auto fresh = DeepLearningServerPropertiesModel::New();
    fresh->SetTaskType(DeepLearningServerPropertiesModel::TASK_IMAGE_TO_IMAGE);
    dls->UpdateServerProperties(fresh, true);
    props = dls->GetServerProperties();
    if(!props)
      return;
    }
  auto *model = props;

  QDialog dlg(this);
  dlg.setWindowTitle(tr("Image-to-Image server configuration"));
  auto *editor = new DeepLearningServerEditor(&dlg);
  editor->SetModel(model);
  auto *bbox = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, &dlg);
  connect(bbox, &QDialogButtonBox::accepted, &dlg, &QDialog::accept);
  connect(bbox, &QDialogButtonBox::rejected, &dlg, &QDialog::reject);
  auto *lay = new QVBoxLayout(&dlg);
  lay->addWidget(editor);
  lay->addWidget(bbox);
  if(dlg.exec() == QDialog::Accepted)
    {
    dls->UpdateServerProperties(model, false);
    dls->SetIsActive(true);
    PopulateServers();
    RefreshServerStatus();
    PopulateModels();
    }
}

void
I2IRunDialog::RefreshServerStatus()
{
  auto *dls = GetDLSModel();
  if(!dls)
    {
    ui->lblServerStatus->setText("Server: deep-learning server model unavailable");
    ui->btnServerStart->setEnabled(false);
    ui->btnServerStop->setEnabled(false);
    return;
    }

  // A URL typed in the dialog overrides every entry: show its last test result
  // and hide the local-server controls (there is nothing to start or install).
  const std::string override_url = m_Model ? m_Model->GetServerUrlOverride() : std::string();
  if(!override_url.empty())
    {
    ui->lblServerStatus->setText(
        m_UrlStatus.isEmpty()
            ? QString("Server: %1 (from the URL field)").arg(QString::fromStdString(override_url))
            : m_UrlStatus);
    ui->btnServerStart->setVisible(false);
    ui->btnServerStop->setVisible(false);
    ui->btnServerSetup->setVisible(false);
    return;
    }

  auto *props = dls->GetServerProperties();
  const bool remote = props && props->GetRemoteConnection();

  if(remote)
    {
    // A remote GPU host: nothing to start or install here. Without an SSH
    // tunnel the app talks to it directly; with one, the tunnel has to be up
    // (the Deep Learning panel owns it), so say so instead of failing silently.
    const QString url = QString::fromStdString(dls->GetServerDisplayURL());
    const bool want_tunnel = props->GetUseSSHTunnel();
    const QString proxy = QString::fromStdString(dls->GetProxyURL());
    if(want_tunnel && proxy.isEmpty())
      ui->lblServerStatus->setText(
          QString("Server: %1 [remote, SSH] - press 'Reconnect' in "
                  "Preferences > Deep Learning to open the tunnel").arg(url));
    else if(want_tunnel)
      ui->lblServerStatus->setText(
          QString("Server: %1 [remote, SSH] via tunnel %2").arg(url, proxy));
    else
      ui->lblServerStatus->setText(QString("Server: %1 [remote]").arg(url));
    ui->btnServerStart->setVisible(false);
    ui->btnServerStop->setVisible(false);
    ui->btnServerSetup->setVisible(false);
    ui->btnServerManage->setEnabled(true);
    return;
    }

  ui->btnServerStart->setVisible(true);
  ui->btnServerStop->setVisible(true);
  ui->btnServerSetup->setVisible(true);

  const bool running = dls->IsLocalServerRunning();
  const int port = dls->GetLocalServerPort();
  const bool have_venv = QFileInfo::exists(GetVEnvPython());

  if(running && port > 0)
    ui->lblServerStatus->setText(
        QString("Server: running on 127.0.0.1:%1").arg(port));
  else if(!have_venv)
    ui->lblServerStatus->setText(
        "Server: not set up - click 'Set up ...' to install the I2I server");
  else
    ui->lblServerStatus->setText("Server: stopped");

  ui->btnServerStart->setEnabled(!running);
  ui->btnServerStop->setEnabled(running);
  ui->btnServerSetup->setEnabled(!running);
}

void
I2IRunDialog::on_btnServerStart_clicked()
{
  auto *dls = GetDLSModel();
  if(!dls)
    return;

  EnsureI2IServerSelected();

  if(!QFileInfo::exists(GetVEnvPython()))
    {
    QMessageBox::information(this, "Image-to-Image server",
        "The I2I server is not installed yet. Click OK to install it now\n"
        "(this downloads a few Python packages), or press 'Set up ...'.");
    RunServerSetup();
    return;
    }

  dls->SetIsActive(true);
  dls->StartLocalServerIfNeeded();
  RefreshServerStatus();
  // Give the process a moment, then refresh the model list
  QTimer::singleShot(1500, this, [this]{ PopulateModels(); RefreshServerStatus(); });
}

void
I2IRunDialog::on_btnServerStop_clicked()
{
  auto *dls = GetDLSModel();
  if(dls)
    dls->StopLocalServer();
  RefreshServerStatus();
}

void
I2IRunDialog::on_btnServerSetup_clicked()
{
  RunServerSetup();
}

void
I2IRunDialog::RunServerSetup()
{
  auto *dls = GetDLSModel();
  if(!dls)
    return;

  EnsureI2IServerSelected();

  const QString venv = dls->GetServerProperties()
      ? QString::fromStdString(dls->GetServerProperties()->GetLocalPythonVEnvPath())
      : GetDefaultVEnvPath();
  const QString venv_python = GetVEnvPython();

  // The I2I server package shipped inside the app bundle
  const QString pkg_dir =
      QCoreApplication::applicationDirPath() + "/share/latimsnap-i2i";

  if(!QFileInfo::exists(pkg_dir))
    {
    QMessageBox::warning(this, "Image-to-Image server",
        QString("Could not find the bundled I2I server package at:\n%1").arg(pkg_dir));
    return;
    }

  // Find a system Python to create the venv if needed
  QString sys_python = QStandardPaths::findExecutable("python3");
  if(sys_python.isEmpty())
    sys_python = QStandardPaths::findExecutable("python");

  // Build the steps to run
  QStringList steps;
  if(!QFileInfo::exists(venv_python))
    {
    if(sys_python.isEmpty())
      {
      QMessageBox::warning(this, "Image-to-Image server",
          "No Python 3 interpreter found on this computer. Install Python 3 first.");
      return;
      }
    steps << QString("\"%1\" -m venv \"%2\"").arg(sys_python, venv);
    }
  steps << QString("\"%1\" -m pip install --upgrade pip").arg(venv_python);
  // GPU inference (falls back to CPU if there is no NVIDIA GPU). onnxruntime-gpu
  // does not pull the CUDA libraries itself, so install the cu13 wheel set too;
  // without these the CUDA provider fails to load (e.g. missing libcurand) and
  // everything silently runs on CPU, which is far too slow for a full volume.
  const QString gpu_wheels =
      "onnxruntime-gpu nvidia-curand nvidia-cublas nvidia-cudnn-cu13 "
      "nvidia-cufft nvidia-cusolver nvidia-cusparse nvidia-cuda-runtime "
      "nvidia-nvjitlink nvidia-cusparselt-cu13";
  steps << QString("\"%1\" -m pip install \"%2\" %3").arg(venv_python, pkg_dir, gpu_wheels);
  // Always refresh the bundled server package itself, even when its version is
  // unchanged, so re-running Set up picks up fixes. --no-deps keeps the GPU
  // wheels installed above from being re-downloaded.
  steps << QString("\"%1\" -m pip install --force-reinstall --no-deps \"%2\"")
               .arg(venv_python, pkg_dir);

  // Simple modal log dialog
  QDialog *dlg = new QDialog(this);
  dlg->setWindowTitle("Setting up the Image-to-Image server");
  dlg->resize(700, 400);
  auto *lay = new QVBoxLayout(dlg);
  auto *log = new QPlainTextEdit(dlg);
  log->setReadOnly(true);
  lay->addWidget(new QLabel(
      "Installing the I2I server into:\n" + venv, dlg));
  lay->addWidget(log);
  auto *bbox = new QDialogButtonBox(QDialogButtonBox::Close, dlg);
  connect(bbox, &QDialogButtonBox::rejected, dlg, &QDialog::reject);
  lay->addWidget(bbox);
  dlg->setAttribute(Qt::WA_DeleteOnClose);

  auto *proc = new QProcess(this);
  proc->setProcessChannelMode(QProcess::MergedChannels);
  connect(proc, &QProcess::readyReadStandardOutput, this,
          [proc, log]{
            log->appendPlainText(QString::fromLocal8Bit(proc->readAllStandardOutput()));
          });
  connect(proc, &QProcess::errorOccurred, this,
          [log](QProcess::ProcessError){ log->appendPlainText("\n[process error]\n"); });

  // Run the steps in order by re-launching on finish
  auto steps_ptr = std::make_shared<QStringList>(steps);
  auto run_next = std::make_shared<std::function<void()>>();
  *run_next = [this, proc, log, steps_ptr, run_next]{
    if(steps_ptr->isEmpty())
      {
      log->appendPlainText("\nDone. You can close this window.");
      RefreshServerStatus();
      return;
      }
    const QString cmd = steps_ptr->takeFirst();
    log->appendPlainText("\n$ " + cmd + "\n");
#if defined(Q_OS_WIN)
    proc->start("cmd", QStringList() << "/c" << cmd);
#else
    proc->start("/bin/sh", QStringList() << "-c" << cmd);
#endif
  };
  connect(proc, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished),
          this, [log, run_next](int code, QProcess::ExitStatus){
            if(code != 0)
              log->appendPlainText(QString("\n[exit code %1]\n").arg(code));
            (*run_next)();
          });

  (*run_next)();
  dlg->exec();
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
  // Make sure the local Image-to-Image server is running - start it if needed.
  // (This dialog always uses an I2I server, never the segmentation one.)
  auto *dls = GetDLSModel();
  EnsureI2IServerSelected();

  // An explicit URL in the dialog wins: no entry plumbing, no local server.
  QString typed = ui->inServerUrl->text().trimmed();
  if(!typed.isEmpty())
    {
    if(!typed.contains("://"))
      typed.prepend("http://");
    while(typed.endsWith("/"))
      typed.chop(1);
    m_Model->SetServerUrlOverride(typed.toStdString());
    }
  else
    {
    m_Model->SetServerUrlOverride(std::string());
    m_UrlStatus.clear();
    }

  if(dls && typed.isEmpty() && IsRemoteServer())
    {
    // Remote GPU host: make sure it is reachable. The SSH tunnel is owned by the
    // Deep Learning panel, so if one is configured but not open, send the user
    // there rather than failing with a mysterious network error.
    dls->SetIsActive(true);
    auto *rp = dls->GetServerProperties();
    if(rp && rp->GetUseSSHTunnel() && dls->GetProxyURL().empty())
      {
      ShowError("The SSH tunnel to the remote Image-to-Image server is not open.\n\n"
                "Open Preferences > Deep Learning, press 'Reconnect', then return "
                "here and press Run again.");
      return;
      }
    }
  else if(dls && typed.isEmpty() && !dls->IsLocalServerRunning())
    {
    if(!QFileInfo::exists(GetVEnvPython()))
      {
      ShowError("The Image-to-Image server is not installed yet. "
                "Click 'Set up ...' to install it.");
      return;
      }
    dls->SetIsActive(true);
    dls->StartLocalServerIfNeeded();
    RefreshServerStatus();
    ShowError("Starting the local Image-to-Image server. Wait until the "
              "Server status shows 'running', then press Run again.");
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
I2IRunDialog::on_buttonBox_rejected()
{
  m_PollTimer->stop();
  m_Model->Reset();
  reject();
}

void
I2IRunDialog::ShowError(const QString &message)
{
  QMessageBox::warning(this, "Image-to-Image", message);
}
