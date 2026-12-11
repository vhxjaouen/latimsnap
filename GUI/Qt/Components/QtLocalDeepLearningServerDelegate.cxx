#include "QtLocalDeepLearningServerDelegate.h"
#include "QProcessOutputTextWidget.h"
#include <QTimer>
#include <QDir>
#include <QCoreApplication>
#include <QPlainTextEdit>
#include <QTcpServer>

quint16
findAvailablePort()
{
  QTcpServer server;
  if (server.listen(QHostAddress::LocalHost, 0))
  {
    quint16 port = server.serverPort();
    server.close(); // You can close it if you just need the port number
    return port;
  }
  else
  {
    qWarning() << "Could not find an available port:" << server.errorString();
    return 0;
  }
}


QtLocalDeepLearningServerDelegate::QtLocalDeepLearningServerDelegate(QObject *parent,
                                                                     QProcessOutputTextWidget *output_widget)
  : QObject(parent)
{
  this->m_OutputWidget = output_widget;
}

int
QtLocalDeepLearningServerDelegate::StartServerIfNeeded(DeepLearningServerPropertiesModel *properties)
{
  // Is a local server configured?
  if(properties && !properties->GetRemoteConnection())
  {
    // Are we already running a local server with these properties?
    if(properties->GetHash() == m_CurrentProcessHash && m_Process && m_Process->state() != QProcess::NotRunning)
    {
      // Return code of 0 means keep same port
      return 0;
    }

    // Shutdown the current process and start over
    if(m_Process)
      terminateProcess(m_Process);
    m_Process = new QProcess(this);

    // Set environment for the process
    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    env.insert("FORCE_COLOR", "1");

    // Let onnxruntime find the CUDA runtime libraries that pip ships as wheels
    // inside the venv (site-packages/nvidia/*/lib). Without this, GPU inference
    // silently falls back to (very slow) CPU.
    {
      QStringList nv_libs;
      QDir vlib(QDir(QString::fromStdString(properties->GetLocalPythonVEnvPath())).filePath("lib"));
      for(const QString &pydir : vlib.entryList(QStringList() << "python*", QDir::Dirs))
        {
        QDir nvdir(vlib.filePath(pydir + "/site-packages/nvidia"));
        for(const QString &pkg : nvdir.entryList(QDir::Dirs | QDir::NoDotAndDotDot))
          {
          QString p = nvdir.filePath(pkg + "/lib");
          if(QDir(p).exists())
            nv_libs << p;
          }
        }
      if(!nv_libs.isEmpty())
        {
        QString ldp = nv_libs.join(":");
        QString cur = env.value("LD_LIBRARY_PATH");
        env.insert("LD_LIBRARY_PATH", cur.isEmpty() ? ldp : ldp + ":" + cur);
        }
    }

    // Run the latimsnap_i2i package that ships WITH THIS APP
    // (share/latimsnap-i2i) rather than whatever copy happens to be installed
    // in the venv. The venv is created once and reused for many app versions,
    // so it can silently hold an older server: a stale server used to
    // misinterpret the ITK <-> model axis order, which does not raise an error
    // - it returns a scrambled volume (the FOV repeated in a grid) that the
    // viewer happily displays. Preferring the bundled package keeps code and
    // app in lockstep; dependencies still come from the venv.
    if(properties->GetTaskType() == DeepLearningServerPropertiesModel::TASK_IMAGE_TO_IMAGE)
    {
      QDir share_dir(QCoreApplication::applicationDirPath() + "/share/latimsnap-i2i");
      if(share_dir.exists())
      {
        QString cur = env.value("PYTHONPATH");
        QString sep(QDir::listSeparator());
        env.insert("PYTHONPATH", cur.isEmpty() ? share_dir.absolutePath()
                                               : share_dir.absolutePath() + sep + cur);
      }
    }

    m_Process->setProcessEnvironment(env);

    // Listen to process events
    connect(m_Process,
            &QProcess::readyReadStandardOutput,
            m_OutputWidget,
            &QProcessOutputTextWidget::appendStdout);
    connect(m_Process,
            &QProcess::readyReadStandardOutput,
            m_OutputWidget,
            &QProcessOutputTextWidget::appendStderr);
    connect(m_Process,
            QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished),
            this,
            &QtLocalDeepLearningServerDelegate::onFinished);
    connect(m_Process,
            &QProcess::started,
            this,
            &QtLocalDeepLearningServerDelegate::onStarted);

    // Find the executable to run
    QDir venv_dir(QString::fromStdString(properties->GetLocalPythonVEnvPath()));
    QString venvPython;
#if defined(Q_OS_WIN)
    venvPython = venv_dir.filePath("Scripts/python.exe");
#else
    venvPython = venv_dir.filePath("bin/python");
#endif

    // Configure the arguments to run
    auto port = findAvailablePort();
    QStringList args;
    if(properties->GetTaskType() == DeepLearningServerPropertiesModel::TASK_IMAGE_TO_IMAGE)
      args << "-m" << "latimsnap_i2i" << "--port" << QString("%1").arg(port) << "--use-colors";
    else
      args << "-m" << "itksnap_dls" << "--port" << QString("%1").arg(port) << "--use-colors";
    if(properties->GetNoSSLVerify())
      args << "-k";
    m_Process->start(venvPython, args);

    // Remember what we started, so repeated Start calls reuse this process and
    // the UI can report the port.
    m_CurrentProcessHash = properties->GetHash();
    m_CurrentProcessPort = port;

    // Show the text output
    m_OutputWidget->clear();
    m_OutputWidget->show();

    // Return the port number on which we started the process
    return port;
  }
  else
  {
    // Shutdown the current process and start over
    if(m_Process)
    {
      terminateProcess(m_Process);
      m_Process = nullptr;
    }
    m_CurrentProcessHash.clear();
    m_CurrentProcessPort = -1;

    // Hide the text output
    m_OutputWidget->hide();

    // Means failed to start
    return -1;
  }
}

void
QtLocalDeepLearningServerDelegate::onStarted()
{
  auto *process = dynamic_cast<QProcess *>(sender());
  if(process)
  {
    m_OutputWidget->clear();
    m_OutputWidget->show();
    m_OutputWidget->appendPlainText("---------------------------------------\n");
    m_OutputWidget->appendPlainText(
      QString("Running %1 %2\n").arg(process->program(), process->arguments().join(" ")));
    m_OutputWidget->appendPlainText("---------------------------------------\n");
    emit ServerStateChanged();
  }
}

void
QtLocalDeepLearningServerDelegate::StopServer()
{
  if(m_Process)
  {
    terminateProcess(m_Process);
    m_Process = nullptr;
  }
  m_CurrentProcessHash.clear();
  m_CurrentProcessPort = -1;
  emit ServerStateChanged();
}

bool
QtLocalDeepLearningServerDelegate::IsServerRunning() const
{
  return m_Process != nullptr && m_Process->state() != QProcess::NotRunning;
}

int
QtLocalDeepLearningServerDelegate::GetServerPort() const
{
  return IsServerRunning() ? m_CurrentProcessPort : -1;
}

void
QtLocalDeepLearningServerDelegate::onFinished(int exitCode, QProcess::ExitStatus status)
{
  auto *process = dynamic_cast<QProcess *>(sender());
  if(process)
  {
    m_OutputWidget->appendPlainText(QString("Process finished with code %1\n").arg(exitCode));
    if(process == m_Process)
    {
      m_CurrentProcessHash.clear();
      m_CurrentProcessPort = -1;
    }
    emit ServerStateChanged();
  }
}

void
QtLocalDeepLearningServerDelegate::terminateProcess(QProcess *process)
{
  // Attempt graceful termination first
  process->terminate();

  // Delete when finished (either normally or by kill)
  QObject::connect(process, &QProcess::finished, process, &QObject::deleteLater);
  QObject::connect(process, &QProcess::errorOccurred, process, &QObject::deleteLater);
}
